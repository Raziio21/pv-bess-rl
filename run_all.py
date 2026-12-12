"""一键复现论文全部主表与图（不含附录 B 的强化学习训练）。

用法（在仓库根目录）：
    python run_all.py            # 默认：数据已在 data/raw 下
    python run_all.py --fetch    # 先联网下载 GD-Spot 与 Open-Meteo 天气
    python run_all.py --quick    # 跳过耗时最长的稳健性情景（robustness.py）
每一步打印用时；任何一步失败立即停止。结果写入 results/，图写入 results/figs/。
"""
import subprocess, sys, time, pathlib
ROOT = pathlib.Path(__file__).parent
PY = sys.executable
args = set(sys.argv[1:])
steps = []
if "--fetch" in args:
    steps += [["scripts/fetch_gd_spot.py", "."], ["scripts/fetch_weather.py"]]
    if not (ROOT / "data/raw/sgcc").exists():   # 实测 15 分钟光伏（Chen & Xu 2022），约 300 MB
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Bob05757/Renewable-energy-generation-input-feature-variables-analysis.git", "data/raw/sgcc"], cwd=ROOT, check=True)
steps += [
    ["scripts/check_data.py", "."],                      # 数据完整性检查
    ["scripts/official_ref_check.py", "."],              # 官方参考价 vs 模型估计
    ["scripts/two_settlement.py", "."],                  # 对照样本：表 3、图 1、表 4（偏差考核）
    ["scripts/extended.py", "."],                        # 主样本：4.6 节逐月与投资
    ["scripts/factorial.py", ".", "ext", "2"],           # 主样本：表 4a 全因子 + 溢价曲线
    ["scripts/factorial.py", ".", "usp", "2"],           # 对照样本：全因子
    ["scripts/firming.py", ".", "base"],                 # 储能补偿预测误差
    ["scripts/firming.py", ".", "ext"],
    ["scripts/node_check.py", "."],                      # 4.7 节：三节点
    ["scripts/curtail_exempt.py", "."],                  # 4.4 节：β1 临界值与弃光豁免敏感性
    ["scripts/tables.py", "."],                          # 理论验证、现金流、年化、退化一致性、15 分钟聚合
    ["scripts/figures.py"],                              # PNG 版图
    ["scripts/hand_check.py", "."],                      # 逐小时手算核对
    ["scripts/extra/run_extra.py", "."],                 # 2026-11-28 补充：表 4（计量规则）、表 S7（自助法）、表 S8（日前预测）
    ["scripts/invest_compare.py", "."],                  # 对照样本投资指标（investment_two_settlement.csv）
    ["scripts/extend_year_proxy.py", "."],               # 附录 B：日度统计量不能替代小时价
    ["scripts/extra/curtail_term.py", ".", "ext"],       # 3.1 节：CfD 损失的固定调度恒等式（楔子项 + 弃光项）
    ["scripts/extra/theory_equiv.py", "."],              # 3.1 节：等楔子等价与包络定理检验
    ["scripts/extra/mpc_oracle.py", "."],                # 4.2 节：已知未来 24 小时实时价的 MPC
    ["scripts/extra/fleet_profile.py", ".", "results/extra_work/fleet"],   # 3.2 节：全省光伏预测曲线与小时标签检验
    ["scripts/extra/soc_boundary.py", "."],               # 命题 1：月界项（2026-12-02）
    ["scripts/extra/penalty_aware.py", ".", "0.1"],       # 表 S12：日前损失分解与计入考核的重调度
    ["scripts/extra/penalty_aware.py", ".", "0.2"],
    ["scripts/extra/penalty_aware.py", ".", "0.3"],
    ["scripts/extra/penalty_aware.py", ".", "0.4"],       # 表 S12：更宽的允许偏差
    ["scripts/extra/penalty_aware.py", ".", "0.5"],
    ["scripts/extra/bootstrap_robust.py", "results/extra_work/daily_base", "5000"],   # 表 S5 的 95% 区间与表 S13
    ["scripts/extra/twostage.py", ".", "0.1"],            # 表 S16：两阶段申报加实时补救
    ["scripts/extra/twostage.py", ".", "0.2"],
    ["scripts/extra/twostage.py", ".", "0.3"],
    ["scripts/extra/twostage.py", ".", "0.4"],            # 表 S16：更宽的允许偏差
    ["scripts/extra/twostage.py", ".", "0.5"],
    ["scripts/extra/interact.py", ".", "2"],              # 表 S17：价格时期 × 机制比例 × 计量系数
    ["scripts/extra/node_proxy.py", "."],                 # 表 S18：节点电价与全省代理价格
    ["scripts/extra/sizing.py", ".", "2"],                # 图 6 与表 S19：储能规模网格
    ["scripts/extra/sizing_fig.py", "results"],           # 图 6
    ["scripts/extra/design_matrix.py", "."],              # 表 S20：支持设计 × 计量方式
    ["scripts/extra/design_matrix.py", ".", "--end-soc"], # 表 S20 说明：期末荷电状态检查
]
if (ROOT / "data/collected/gd_generator_side_da_20260917_20261128.xlsx").exists():
    steps.append(["scripts/extra/da_plan_ext.py", "."])  # 3.3 节：可实施日前计划延长至 2026-11-18
if (ROOT / "data/raw/sgcc").exists():
    steps.append(["scripts/real15.py", "."])            # 6.3 节：实测 15 分钟出力检验
if "--quick" not in args:
    steps.insert(4, ["scripts/robustness.py", ".", "2"])   # 第 5 节表 7：稳健性（对照样本，最慢）
    steps.insert(5, ["scripts/robustness.py", ".", "2", "ext"])   # 第 5 节表 8：稳健性（主样本）
t0 = time.time()
for s in steps:
    t = time.time()
    print(f"\n=== {' '.join(s)} ===", flush=True)
    subprocess.run([PY, *s], cwd=ROOT, check=True)
    print(f"--- 用时 {time.time() - t:.0f} 秒", flush=True)
print(f"\n全部完成，总用时 {(time.time() - t0) / 60:.1f} 分钟")
