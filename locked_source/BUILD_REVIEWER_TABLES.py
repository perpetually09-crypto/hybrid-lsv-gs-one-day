from pathlib import Path
import pandas as pd
from scipy import stats
from RUN_COMPLETE_VALIDATION import holm

def build_review(out):
 out=Path(out);df=pd.read_csv(out/'ALL_RUNS.csv');df=df[df.error.isna()].copy();df['utility']=pd.to_numeric(df.utility,errors='coerce')
 main=df[(df.experiment=='MAIN')&(df.method=='LSV_GS')&(df['size']==65)&(df.budget==500)]
 ab=df[(df.experiment=='ABLATION')&(df.method=='LSV_GS')]
 if not ab.empty:
  joined=pd.concat([main.assign(experiment='ABLATION',variant='FULL_REFERENCE'),ab],ignore_index=True)
  joined.groupby(['profile','variant']).agg(n=('utility','count'),mean=('utility','mean'),sd=('utility','std')).reset_index().to_csv(out/'TABLE2_ABLATION.csv',index=False)
  tests=[]
  for profile,g in joined.groupby('profile'):
   pv=g.pivot_table(index='seed',columns='variant',values='utility',aggfunc='first')
   if 'FULL_REFERENCE' not in pv:continue
   temp=[]
   for variant in ('NO_MACRO','NO_LOCAL','NO_FINAL'):
    if variant not in pv:continue
    z=pv[['FULL_REFERENCE',variant]].dropna();diff=z.FULL_REFERENCE-z[variant]
    if len(diff)==0:continue
    p=1.0 if (diff.abs()<1e-12).all() else float(stats.wilcoxon(diff).pvalue)
    temp.append(dict(profile=profile,variant=variant,n=len(diff),mean_difference=diff.mean(),p_raw=p))
   adj=holm([r['p_raw'] for r in temp]) if temp else []
   for row,p in zip(temp,adj):row['p_holm_within_profile']=p;tests.append(row)
  pd.DataFrame(tests).to_csv(out/'TABLE2_ABLATION_PAIRED_TESTS.csv',index=False)
 other=df[(df.method=='LSV_GS')&(df.experiment.isin(['BUDGET','SIZE']))]
 if not other.empty:
  joined=pd.concat([main.assign(experiment='REFERENCE'),other],ignore_index=True)
  joined.groupby(['experiment','profile','size','budget']).agg(n=('utility','count'),mean=('utility','mean'),sd=('utility','std'),mean_observed_calls=('observed_evaluate_itinerary_calls','mean'),mean_runtime_ms=('total_runtime_ms','mean')).reset_index().to_csv(out/'TABLE3_SENSITIVITY.csv',index=False)
 print('Reviewer tables updated')
if __name__=='__main__':build_review(Path('FINAL_ONE_DAY_RESULTS'))
