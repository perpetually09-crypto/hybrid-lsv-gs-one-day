from pathlib import Path
import json
import pandas as pd
import numpy as np
from RUN_COMPLETE_VALIDATION import holm
from scipy import stats
METHODS=['LSV_GS','GA','VNS','ILS','HC','TS','SA','TA','LAHC','GREEDY']
PROFILES=['Heritage','Religious','Food & Community','Recreation']
def build(out):
 out=Path(out);out.mkdir(exist_ok=True,parents=True)
 f=out/'ALL_RUNS.csv'
 if not f.exists():return
 df=pd.read_csv(f);df=df[df['error'].isna()] if 'error' in df else df
 if df.empty:return
 df['utility']=pd.to_numeric(df['utility'],errors='coerce')
 main=df[(df.experiment=='MAIN')&(df.days==1)&(df['size']==65)&(df['variant']=='FULL')]
 summary=main.groupby(['profile','method']).agg(n=('utility','count'),mean=('utility','mean'),sd=('utility','std')).reset_index()
 summary['profile']=pd.Categorical(summary.profile,PROFILES,ordered=True);summary['method']=pd.Categorical(summary.method,METHODS,ordered=True)
 summary.sort_values(['profile','method']).to_csv(out/'TABLE1_MAIN.csv',index=False)
 if 'observed_evaluate_itinerary_calls' in main:
  main.groupby(['profile','method']).agg(n=('utility','count'),mean_observed_calls=('observed_evaluate_itinerary_calls','mean'),min_observed_calls=('observed_evaluate_itinerary_calls','min'),max_observed_calls=('observed_evaluate_itinerary_calls','max')).to_csv(out/'EVALUATION_ACCOUNTING.csv')
 ab=df[(df.experiment=='ABLATION')&(df.method=='LSV_GS')]
 if not ab.empty:ab.groupby(['profile','variant']).agg(n=('utility','count'),mean=('utility','mean'),sd=('utility','std')).to_csv(out/'TABLE2_ABLATION.csv')
 other=df[df.experiment.isin(['BUDGET','SIZE'])]
 if not other.empty:other.groupby(['experiment','profile','size','budget','method']).agg(n=('utility','count'),mean=('utility','mean'),sd=('utility','std')).to_csv(out/'TABLE3_SENSITIVITY.csv')
 conv=out/'CONVERGENCE.csv'
 if conv.exists():
  c=pd.read_csv(conv)
  if not c.empty and {'profile','method','seed','full_evaluations','best_utility'}.issubset(c.columns):
   c.to_csv(out/'FIG2_CONVERGENCE_RAW.csv',index=False)
   c.groupby(['profile','method','full_evaluations']).agg(n=('best_utility','count'),mean=('best_utility','mean'),sd=('best_utility','std')).reset_index().to_csv(out/'FIG2_CONVERGENCE_PLOT.csv',index=False)
 print('Publication CSV files refreshed in',out)
if __name__=='__main__':
 import sys
 build(Path(sys.argv[1]) if len(sys.argv)>1 else Path('FINAL_ONE_DAY_RESULTS'))
