"""训练并评估 RL 策略，与基线在同一测试窗口上对比。

用法：
  python scripts/train_rl.py --root . --plant A --steps 1500000 --seed 0
  python scripts/train_rl.py ... --features              # 加全省预测与昨日偏差特征
  python scripts/train_rl.py ... --features --residual   # 以 MPC 动作为基础，只学修正量
  python scripts/train_rl.py ... --train-end 2026-03-01 --test-start 2026-03-01 --test-end 2026-04-01 \
        --resume runs/xxx/model.zip --tag roll03         # 滚动重训
输出：{out}/{plant}_{algo}{_feat}{_res}_s{seed}{_tag}/ 下的 model.zip、eval.csv、test_dispatch.csv
"""
import argparse
import json
import pathlib
import time

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv

import exp
from pvbess import PVBessEnv, baselines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default=None, help="输出目录的上级，默认 {root}/runs")
    ap.add_argument("--plant", default="A", choices=list(exp.PLANTS))
    ap.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    ap.add_argument("--steps", type=int, default=1_500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--residual-scale", type=float, default=1.0)
    ap.add_argument("--train-end", default=exp.TEST_START)
    ap.add_argument("--test-start", default=exp.TEST_START)
    ap.add_argument("--test-end", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    df, P, V, _, bp, ep = exp.prepare(a.root, a.plant)
    n = len(df)
    tr_hi = int((df.index < a.train_end).sum())
    te_lo = int((df.index < a.test_start).sum())
    te_hi = n if a.test_end is None else int((df.index < a.test_end).sum())
    name = f"{a.plant}_{a.algo}{'_feat' if a.features else ''}{'_res' if a.residual else ''}_s{a.seed}{'_' + a.tag if a.tag else ''}"
    out = pathlib.Path(a.out or pathlib.Path(a.root) / "runs") / name
    out.mkdir(parents=True, exist_ok=True)

    # 残差模式：MPC 参考轨迹。训练段和测试段分别从初始电量起算，互不泄漏
    ref_a = ref_soc = None
    if a.residual:
        ref_a, ref_soc = np.zeros(n), np.full(n, bp.soc_init)
        for lo, hi in {(0, tr_hi), (te_lo, te_hi)}:
            cache = out.parent / f"mpc_ref_{a.plant}_{lo}_{hi}.npz"
            if cache.exists():
                z = np.load(cache)
                ra, rs = z["a"], z["soc"]
            else:
                r = baselines.mpc(df.iloc[lo:hi], bp, ep, P[lo:hi], V[lo:hi])
                ra = r["p_bat_mw"].to_numpy() / bp.power_mw
                rs = np.concatenate([[bp.soc_init], r["soc"].to_numpy()[:-1]])   # 每步开始时的电量
                np.savez(cache, a=ra, soc=rs)
            ref_a[lo:hi], ref_soc[lo:hi] = ra, rs
    kw = dict(extra_features=a.features, ref_action=ref_a, ref_soc=ref_soc, residual_scale=a.residual_scale)

    def make(i):
        def f():
            e = PVBessEnv(df, bp, ep, random_start=True, t_range=(0, tr_hi), **kw)
            e.reset(seed=a.seed * 100 + i)
            return e
        return f

    venv = DummyVecEnv([make(i) for i in range(a.n_envs)])
    if a.resume:
        model = (PPO if a.algo == "ppo" else SAC).load(a.resume, env=venv, learning_rate=a.lr)
    elif a.algo == "ppo":
        pk = dict(net_arch=[128, 128])
        if a.residual:
            pk["log_std_init"] = -1.5        # 初始动作噪声小，起点接近 MPC
        model = PPO("MlpPolicy", venv, seed=a.seed, n_steps=1024, batch_size=512, n_epochs=10,
                    gamma=0.995, gae_lambda=0.95, learning_rate=a.lr, ent_coef=0.0, clip_range=0.2,
                    policy_kwargs=pk, verbose=0)
    else:
        model = SAC("MlpPolicy", venv, seed=a.seed, gamma=0.995, learning_rate=a.lr,
                    batch_size=256, buffer_size=300_000, train_freq=4, gradient_steps=4,
                    policy_kwargs=dict(net_arch=[128, 128]), verbose=0)
    t0 = time.time()
    if a.steps > 0:
        model.learn(total_timesteps=a.steps, reset_num_timesteps=not a.resume)
    model.save(out / "model")
    print(f"{name}: 训练 {a.steps} 步，用时 {time.time() - t0:.0f} 秒，累计 {model.num_timesteps} 步")

    def policy(obs):
        return model.predict(obs, deterministic=True)[0]

    rows = []
    wins = {"train_tail": (max(tr_hi - 2136, 0), tr_hi), "test": (te_lo, te_hi)}
    for wname, (lo, hi) in wins.items():
        kw_eval = dict(kw)
        if a.residual and wname == "train_tail":
            # 训练末段的参考轨迹是从训练段开头连续算下来的，评估时电量从 0.5 起步，略有出入
            pass
        env = PVBessEnv(df, bp, ep, random_start=False, t_range=(lo, hi), **kw_eval)
        d = df.iloc[lo:hi]
        res = {**exp.eval_baselines(df, P, V, lo, hi, bp, ep), "RL": env.evaluate(policy)}
        t = exp.table(res, d, bp, ep)
        exp.show(t, f"{name} {wname} {d.index[0].date()}..{d.index[-1].date()}")
        net = {k: v["revenue"] + v["cfd_accrual"] - v["deg_cost"] for k, v in res.items()}
        if wname == "test":
            m = pd.DataFrame({k: (v - net["无储能"]).groupby(v.index.to_period("M")).sum() / 1e4
                              for k, v in net.items() if k != "无储能"}).round(1)
            print("  测试期各月储能增收（万元，未年化）:\n" + m.to_string())
            m.to_csv(out / "test_monthly.csv", encoding="utf-8-sig")
            res["RL"].join(d[["price", "price_da", "pv_mw", "pv_fcst"]]).to_csv(out / "test_dispatch.csv")
        t = t.reset_index()
        t.insert(0, "window", wname)
        rows.append(t)
    ev = pd.concat(rows, ignore_index=True)
    ev.insert(0, "run", name)
    ev["timesteps"] = model.num_timesteps
    ev.to_csv(out / "eval.csv", index=False, encoding="utf-8-sig")
    (out / "config.json").write_text(json.dumps(vars(a), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
