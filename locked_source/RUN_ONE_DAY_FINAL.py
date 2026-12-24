"""Locked algorithm one-day runner with observational evaluation-call accounting."""
from __future__ import annotations
import argparse,csv,hashlib,json,sys,traceback
from pathlib import Path
from RUN_COMPLETE_VALIDATION import METHODS,run_one,result_row,append_csv,key,done_keys,summarize,subproblem
from config.settings import DATASET_FILENAME
from data.loader import load_problem
from experience.base_utility import build_profile_utilities
from core.evaluator import evaluate_itinerary
ROOT=Path(__file__).resolve().parent
PROFILES=('Heritage','Religious','Food & Community','Recreation')
FIELDS=['experiment','profile','days','size','budget','seed','method','variant','utility','feasible','visited_pois','travel_minutes','waiting_minutes','search_evaluations_reported','initialization_evaluations_reported','total_evaluations_reported','search_runtime_ms','total_runtime_ms','evaluations_to_best','stop_reason','error','observed_evaluate_itinerary_calls','accounting_definition']
class EvalObserver:
    def __init__(self):self.calls=0;self.target=evaluate_itinerary.__code__;self.previous=None
    def _trace(self,frame,event,arg):
        if event=='call' and frame.f_code is self.target:self.calls+=1
    def __enter__(self):self.previous=sys.getprofile();sys.setprofile(self._trace);return self
    def __exit__(self,*args):sys.setprofile(self.previous)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('smoke','pilot','full'),default='full');ap.add_argument('--seeds',type=int,default=None);ap.add_argument('--output',default='FINAL_ONE_DAY_RESULTS');args=ap.parse_args()
    seeds=args.seeds or {'smoke':1,'pilot':3,'full':30}[args.mode]
    if seeds<1:raise ValueError('seeds >= 1 required')
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    dataset=ROOT/DATASET_FILENAME
    protocol={'scope':'ONE DAY, FOUR PROFILES','mode':args.mode,'seeds':list(range(seeds)),'profiles':PROFILES,'methods':METHODS,'search_budget':500,'budget_rule':'LEGACY SEARCH BUDGET UNCHANGED','accounting':'observed calls to core.evaluator.evaluate_itinerary using Python profiler; diagnostic only; not equal total budget','dataset_sha256':hashlib.sha256(dataset.read_bytes()).hexdigest(),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'method_source_sha256':hashlib.sha256((ROOT/'RUN_COMPLETE_VALIDATION.py').read_bytes()).hexdigest(),'note':'Observer does not modify optimization operators, RNG, or stopping rules. Calls to other utility functions are not included.'}
    (out/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')
    p=load_problem(dataset);done=done_keys(out/'ALL_RUNS.csv')
    profiles=PROFILES[:1] if args.mode=='smoke' else PROFILES
    jobs=[(profile,seed,method) for profile in profiles for seed in range(seeds) for method in METHODS]
    for index,(profile,seed,method) in enumerate(jobs,1):
        stub=dict(experiment='MAIN',profile=profile,days=1,size=65,budget=500,seed=seed,method=method,variant='FULL')
        if key(stub) in done:continue
        try:
            u=build_profile_utilities(p,profile)
            with EvalObserver() as observer:r=run_one(p,u,profile,1,seed,method,500,'FULL')
            row=result_row(r,'MAIN',profile,1,65,500,seed,method,'FULL');row['observed_evaluate_itinerary_calls']=observer.calls;row['accounting_definition']='evaluate_itinerary function-entry calls (includes initialization when called)'
            for c in (getattr(r,'convergence_rows',None) or []):
                append_csv(out/'CONVERGENCE.csv',{**stub,**c},['experiment','profile','days','size','budget','seed','method','variant','generation','step','iteration','full_evaluations','best_utility','mean_utility','population_size','population_diversity'])
        except Exception as e:
            row={**stub,'error':repr(e)}
            with (out/'ERRORS.log').open('a',encoding='utf-8') as f:f.write(traceback.format_exc()+'\n')
        append_csv(out/'ALL_RUNS.csv',row,FIELDS)
        if not row.get('error'):done.add(key(stub))
        print(f'{index}/{len(jobs)} {profile} seed={seed} {method}: {row.get("utility",row.get("error"))}; observed_calls={row.get("observed_evaluate_itinerary_calls", "NA")}',flush=True)
    summarize(out)
    from BUILD_PUBLICATION_OUTPUTS import build
    build(out)
if __name__=='__main__':main()
