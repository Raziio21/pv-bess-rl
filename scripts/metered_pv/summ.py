import pandas as pd, numpy as np
R="/home/claude/pv-bess-rl/results/"
ann=(1-1.06**-15)/0.06
def tab(f):
    t=pd.read_csv(R+f)
    t=t[(t.ratio.isin([0.0,0.5]))]
    def g(cfd,mode,k,strat):
        q=t[(t.cfd==cfd)&(t["mode"]==mode)&(t.strategy==strat)]
        if cfd=="on": q=q[q.k==k]
        return q.iloc[0]
    rows=[]
    for i,(cfd,mode,k) in enumerate([("off","PT",None),("off","TS",None),("on","PT",1),("on","TS",1),("on","PT",0),("on","TS",0)],1):
        impl = "MPC" if mode=="PT" else "日前计划（前一日价）"
        pf = "完美预见" if mode=="PT" else "完美预见（实时价）"
        a=g(cfd,mode,k,impl); rd = g(cfd,mode,k,"日前计划 + 实时 MPC 重调度")["bess_value_wan"] if mode=="TS" else np.nan
        rows.append(dict(setting=i,impl=a.bess_value_wan/100, rd=rd/100, pf=g(cfd,mode,k,pf).bess_value_wan/100,
                         gross=(a.bess_value_wan*1e4+60*a.eq_cycles*2*32)/1e6))
    d=pd.DataFrame(rows); d["breakeven"]=d.gross*1e6*ann/(1+0.015*ann)/40000
    return d
out={}
import sys
for tag in (sys.argv[1:] or ["","_hk2022","_hk2023","_hk2022_pf","_hk2023_pf"]):
    out[tag or "sim"]=tab(f"factorial_ext{tag}.csv")
    print(tag or "sim"); print(out[tag or "sim"].round(2).to_string(index=False))
pass
