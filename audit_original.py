"""Statistical and route-level audit of the locked main results."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

EPS=1e-9


def holm(values):
    order=np.argsort(values)
    adjusted=np.empty(len(values))
    adjusted[order]=np.minimum(1,np.maximum.accumulate(values[order]*np.arange(len(values),0,-1)))
    return adjusted


def permutation_mean_test(a,b,rng):
    # Separate exchangeability assumption. This sensitivity check ignores
    # seed blocking and should not be used as confirmation of independence.
    combined=np.concatenate([a,b])
    total=combined.sum()
    observed=abs(a.mean()-b.mean())
    count=0
    for _ in range(20):
        selected=np.argpartition(rng.random((1000,len(combined))),len(a)-1,axis=1)[:,:len(a)]
        perm_left=combined[selected].sum(axis=1)
        simulated=np.abs((2*perm_left-total)/len(a))
        count+=np.count_nonzero(simulated>=observed-EPS)
    return (count+1)/20001


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).parent/"locked_source"/"FINAL_ONE_DAY_RESULTS")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    d=pd.read_csv(args.source/"ALL_RUNS.csv").query("experiment=='MAIN'")
    archived=pd.read_csv(args.source/"PAIRED_TESTS.csv")
    output=[]
    practical=[]
    for profile,run in d.groupby("profile"):
        by_method=run.groupby("method").utility.mean().drop("LSV_GS")
        top=by_method.idxmax()
        a=run[run.method=="LSV_GS"].set_index("seed").sort_index()
        interim=[]
        for baseline in by_method.index:
            b=run[run.method==baseline].set_index("seed").sort_index()
            assert a.index.equals(b.index)
            t=a.utility.to_numpy()-b.utility.to_numpy()
            t=np.where(abs(t)<=EPS,0,t)
            pos=np.count_nonzero(t>0)
            neg=np.count_nonzero(t<0)
            tp=float(wilcoxon(t).pvalue) if pos+neg else 1.0
            assert abs(tp-archived.loc[(archived.profile==profile)&(archived.baseline==baseline),"p_raw"].iloc[0])<1e-9
            p=binomtest(pos,pos+neg).pvalue if pos+neg else 1.0
            q=permutation_mean_test(a.utility.to_numpy(),b.utility.to_numpy(),np.random.default_rng(20261215))
            interim.append(dict(profile=profile,baseline=baseline,n=len(t),mean_delta=t.mean(),
                                wins=pos,losses=neg,paired_wilcoxon_p=tp,paired_sign_p=p,
                                unpaired_permutation_p=q))
            if baseline==top:
                for field in ("utility","visited_pois","waiting_minutes","travel_minutes",
                              "total_runtime_ms","observed_evaluate_itinerary_calls"):
                    delta=(a[field]-b[field]).to_numpy()
                    rng=np.random.default_rng(20261215)
                    low,high=np.quantile(rng.choice(delta,(50000,len(delta))).mean(axis=1),[0.025,0.975])
                    practical.append(dict(profile=profile,baseline=baseline,metric=field,n=len(delta),
                                          hybrid_mean=a[field].mean(),baseline_mean=b[field].mean(),
                                          difference=delta.mean(),ci_low=low,ci_high=high))
        f=pd.DataFrame(interim)
        for k in ("paired_wilcoxon_p","paired_sign_p","unpaired_permutation_p"):
            f[k+"_holm"]=holm(f[k].to_numpy())
        output.append(f)
    args.out.mkdir(parents=True,exist_ok=True)
    pd.concat(output,ignore_index=True).to_csv(args.out/"inferential_sensitivity.csv",index=False)
    pd.DataFrame(practical).to_csv(args.out/"practical_pair_differences.csv",index=False)
    print("Reproduced 36 archived Wilcoxon p-values and added two diagnostic analyses.")


if __name__=="__main__":
    main()
