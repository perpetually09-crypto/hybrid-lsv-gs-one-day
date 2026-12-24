"""LOCKED supplementary experiments. No changes to optimization algorithms or main results."""
from pathlib import Path
import argparse,hashlib,json,traceback,csv,sys
from RUN_COMPLETE_VALIDATION import run_one,result_row,append_csv,key,done_keys,subproblem
from RUN_ONE_DAY_FINAL import EvalObserver,FIELDS,PROFILES
from config.settings import DATASET_FILENAME
from data.loader import load_problem
from experience.base_utility import build_profile_utilities
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'FINAL_ONE_DAY_RESULTS'
JOBS=[]
for profile in PROFILES:
 for seed in range(30):
  for variant in ('NO_MACRO','NO_LOCAL','NO_FINAL'):JOBS.append(('ABLATION',profile,65,500,seed,variant))
  for budget in (250,1000):JOBS.append(('BUDGET',profile,65,budget,seed,'FULL'))
  for size in (25,45):JOBS.append(('SIZE',profile,size,500,seed,'FULL'))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('smoke','pilot','full'),default='full');a=ap.parse_args()
 OUT.mkdir(exist_ok=True,parents=True)
 plan=dict(scope='Original one-day supplementary experiments', profiles=PROFILES, variants=['NO_MACRO','NO_LOCAL','NO_FINAL'], budgets=[250,1000], deterministic_prefix_sizes=[25,45])
 expected=hashlib.sha256((ROOT/DATASET_FILENAME).read_bytes()).hexdigest()
 old=json.loads((OUT/'PROTOCOL.json').read_text(encoding='utf-8'))
 if expected!=old['dataset_sha256']:raise RuntimeError('DATASET HASH MISMATCH: stop, do not combine results')
 old_source=hashlib.sha256((ROOT/'RUN_COMPLETE_VALIDATION.py').read_bytes()).hexdigest()
 if old_source!=old['method_source_sha256']:raise RuntimeError('SOURCE HASH MISMATCH: stop, do not combine results')
 (OUT/'SUPPLEMENT_PROTOCOL.json').write_text(json.dumps({**plan,'dataset_sha256':expected,'method_source_sha256':old_source,'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'mode':a.mode},indent=2,ensure_ascii=False),encoding='utf-8')
 p=load_problem(ROOT/DATASET_FILENAME);cache={65:p};done=done_keys(OUT/'ALL_RUNS.csv')
 jobs=JOBS if a.mode=='full' else [j for j in JOBS if j[1]=='Heritage' and j[4]<(1 if a.mode=='smoke' else 3)]
 print('Supplementary jobs',len(jobs),'completed',sum(key(dict(experiment=e,profile=prof,days=1,size=s,budget=b,seed=seed,method='LSV_GS',variant=v)) in done for e,prof,s,b,seed,v in jobs),flush=True)
 for i,(exp,profile,size,budget,seed,variant) in enumerate(jobs,1):
  stub=dict(experiment=exp,profile=profile,days=1,size=size,budget=budget,seed=seed,method='LSV_GS',variant=variant)
  if key(stub) in done:continue
  try:
   if size not in cache:cache[size]=subproblem(p,size)
   pp=cache[size];u=build_profile_utilities(pp,profile)
   with EvalObserver() as observer:r=run_one(pp,u,profile,1,seed,'LSV_GS',budget,variant)
   row=result_row(r,exp,profile,1,size,budget,seed,'LSV_GS',variant)
   row['observed_evaluate_itinerary_calls']=observer.calls
   row['accounting_definition']='evaluate_itinerary function entry calls, observational only'
   for c in (getattr(r,'convergence_rows',None) or []):
    append_csv(OUT/'CONVERGENCE.csv',{**stub,**c},['experiment','profile','days','size','budget','seed','method','variant','generation','step','iteration','full_evaluations','best_utility','mean_utility','population_size','population_diversity'])
  except Exception as ex:
   row={**stub,'error':repr(ex)}
   with (OUT/'SUPPLEMENT_ERRORS.log').open('a',encoding='utf-8') as f:f.write(traceback.format_exc()+'\n')
  append_csv(OUT/'ALL_RUNS.csv',row,FIELDS)
  if not row.get('error'):done.add(key(stub))
  print(f'{i}/{len(jobs)} {exp} {profile} size={size} budget={budget} seed={seed} {variant}: {row.get("utility",row.get("error"))}',flush=True)
 from RUN_COMPLETE_VALIDATION import summarize
 summarize(OUT)
 from BUILD_PUBLICATION_OUTPUTS import build
 build(OUT)
 from BUILD_REVIEWER_TABLES import build_review
 build_review(OUT)
if __name__=='__main__':main()
