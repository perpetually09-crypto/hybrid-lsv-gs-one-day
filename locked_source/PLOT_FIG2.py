import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('FINAL_ONE_DAY_RESULTS')
p=out/'FIG2_CONVERGENCE_RAW.csv'
if not p.exists():raise SystemExit('No convergence raw data; run experiments first')
df=pd.read_csv(p)
profiles=['Heritage','Religious','Food & Community','Recreation']
fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True)
for ax,profile in zip(axes.flat,profiles):
 for method in ('LSV_GS','GA','VNS','ILS'):
  x=df[(df.profile==profile)&(df.method==method)]
  if x.empty:continue
  y=x.groupby('full_evaluations')['best_utility'].mean().sort_index()
  ax.plot(y.index,y.values,label=method)
 ax.set_title(profile);ax.set_xlabel('Algorithm-reported search evaluations');ax.set_ylabel('Best utility');ax.legend(fontsize=7)
fig.tight_layout();fig.savefig(out/'FIG2_CONVERGENCE.png',dpi=250);fig.savefig(out/'FIG2_CONVERGENCE.pdf');plt.close(fig)
