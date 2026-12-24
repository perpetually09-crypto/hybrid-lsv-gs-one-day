"""Regenerate the original nominal-evaluation convergence figure and audit its endpoints."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

PROFILES=("Heritage","Religious","Food & Community","Recreation")
METHODS=("LSV_GS","GA","VNS","SA","GREEDY","TS","ILS","HC","TA","LAHC")
GRID=np.arange(0,501,10)
STYLES=(("#111111","-",""),("#0072B2","--","o"),("#E69F00",":","^"),
        ("#009E73","-.","s"),("#777777","--",""),("#CC79A7",":","D"),
        ("#D55E00","-.","v"),("#56B4E9","--","P"),("#8B5E3C",":","x"),("#6A3D9A","-.","*"))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).parent/"locked_source"/"FINAL_ONE_DAY_RESULTS")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    source=pd.read_csv(args.source/"CONVERGENCE.csv").query("experiment=='MAIN'")
    runs=pd.read_csv(args.source/"ALL_RUNS.csv").query("experiment=='MAIN'")
    rows=[]
    for (profile,method,seed),d in source.groupby(["profile","method","seed"]):
        changes=d.groupby("full_evaluations").best_utility.max().sort_index().cummax()
        for count,val in changes.reindex(GRID,method="ffill").items():
            rows.append(dict(profile=profile,method=method,seed=seed,counter=count,utility=val))
    per_seed=pd.DataFrame(rows)
    assert len(per_seed)==1200*len(GRID)
    curves=per_seed.groupby(["profile","method","counter"]).utility.agg(["mean","std","count"]).reset_index()
    endpoints=curves[curves.counter.eq(500)].merge(
        runs.groupby(["profile","method"]).utility.mean().rename("table3_reconstructed").reset_index(),
        on=["profile","method"],validate="one_to_one")
    assert len(endpoints)==40 and np.allclose(endpoints["mean"],endpoints.table3_reconstructed,rtol=0,atol=1e-10)
    greedy=source[source.method.eq("GREEDY")].sort_values("full_evaluations").groupby(["profile","seed"]).first()
    assert len(greedy)==120 and greedy.full_evaluations.eq(1).all() and greedy.best_utility.eq(0).all()
    nominal_0=curves[curves.method.eq("GREEDY")&curves.counter.eq(0)]
    assert nominal_0["count"].eq(0).all() and nominal_0["mean"].isna().all()
    args.out.mkdir(parents=True,exist_ok=True)
    curves.to_csv(args.out/"figure2_curve_values.csv",index=False)
    endpoints.to_csv(args.out/"figure2_terminal_consistency.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(9.0,6.4),layout="constrained",sharex=True)
    fig.supxlabel("Reported nominal search evaluations",fontsize=11)
    fig.supylabel("Mean best-so-far experience utility",fontsize=11)
    for i,(profile,ax) in enumerate(zip(PROFILES,axes.flat)):
        panel=curves[curves.profile.eq(profile)]
        for method,(color,line,marker) in zip(METHODS,STYLES):
            m=panel[panel.method.eq(method)]
            ax.plot(m.counter,m["mean"],label="Hybrid LSV-GS" if method=="LSV_GS" else method,
                    color=color,ls=line,marker=marker,markevery=8,ms=3.3,
                    linewidth=2.1 if method=="LSV_GS" else 1.25,
                    zorder=10 if method=="LSV_GS" else 2)
        ax.set_title(f"({chr(97+i)}) {profile}",loc="left",fontsize=10.5)
        ax.set_xticks(np.arange(0,501,100))
        ax.tick_params(labelsize=9)
        ax.grid(alpha=0.22,linewidth=0.6)
        ax.set_xlim(0,500)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncol=5,fontsize=9,frameon=False)
    fig.savefig(args.out/"Figure_2_nominal_convergence.pdf",bbox_inches="tight")
    fig.savefig(args.out/"Figure_2_nominal_convergence.png",dpi=300,bbox_inches="tight")


if __name__=="__main__":
    main()
