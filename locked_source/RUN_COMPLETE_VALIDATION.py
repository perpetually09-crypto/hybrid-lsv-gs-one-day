from __future__ import annotations
import csv,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from config.settings import PROFILE_CATEGORY_PREFERENCES
from core.models import TourismProblem
from proposed.lsv_gs import LSVGSConfig,run_lsv_gs
from baselines.genetic_algorithm import GAConfig,run_genetic_algorithm
from baselines.vns import VNSConfig,run_variable_neighborhood_search
from baselines.simulated_annealing import SAConfig,run_simulated_annealing
from baselines.greedy import GreedyConfig,run_greedy_utility_search
from ADDITIONAL_ALGORITHMS import METHODS_EXTRA,run_extra

PROFILES=tuple(PROFILE_CATEGORY_PREFERENCES)
METHODS=('LSV_GS','GA','VNS','SA','GREEDY')+METHODS_EXTRA
FIELDS=['experiment','profile','days','size','budget','seed','method','variant','utility','feasible','visited_pois','travel_minutes','waiting_minutes','search_evaluations_reported','initialization_evaluations_reported','total_evaluations_reported','search_runtime_ms','total_runtime_ms','evaluations_to_best','stop_reason','error']
def append_csv(path,record,fields=FIELDS):
    exists=path.exists() and path.stat().st_size>0
    with path.open('a',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');
        if not exists:w.writeheader()
        w.writerow(record);f.flush()
def key(r):return tuple(str(r.get(x,'')) for x in ['experiment','profile','days','size','budget','seed','method','variant'])
def done_keys(path):
    if not path.exists():return set()
    with path.open(encoding='utf-8-sig',newline='') as f:return {key(r) for r in csv.DictReader(f) if not r.get('error')}
def subproblem(p,size):
    if size>=len(p.attraction_ids):return p
    # Stable deterministic prefix by node id. No post-hoc optimization of subset.
    selected=set(sorted(p.attraction_ids)[:size]);keep=selected|set(p.depot_ids)
    return TourismProblem(p.dataset_path,{i:n for i,n in p.nodes.items() if i in keep},{ij:v for ij,v in p.distance_km.items() if ij[0] in keep and ij[1] in keep},{ij:v for ij,v in p.travel_minutes.items() if ij[0] in keep and ij[1] in keep})
def run_one(p,utilities,profile,days,seed,method,budget,variant):
    if days != 1:
        raise ValueError("This experiment uses one-day itineraries.")
    if method in METHODS_EXTRA:return run_extra(p,utilities,profile,days,seed,method,budget)
    if method=='LSV_GS':
        opts=dict(evaluation_budget=budget,population_size=20,elite_count=2,tournament_size=3,crossover_rate=.80,mutation_rate=.15,stagnation_limit=150,exploration_rate=.12,macro_rate_1d=.25,one_day_local_refinement=True,local_refinement_samples=4,local_refinement_trigger='MACRO_FEASIBLE',one_day_final_refinement_budget=min(80,max(0,budget//5)),final_refinement_samples_per_round=8)
        if variant=='NO_MACRO':opts.update(macro_rate_1d=0)
        if variant=='NO_LOCAL':opts.update(one_day_local_refinement=False,one_day_final_refinement_budget=0)
        if variant=='NO_FINAL':opts.update(one_day_final_refinement_budget=0)
        return run_lsv_gs(p,utilities,profile,days,seed,LSVGSConfig(**opts))
    if method=='GA':return run_genetic_algorithm(p,utilities,profile,days,seed,GAConfig(evaluation_budget=budget,population_size=20,elite_count=2,tournament_size=3,crossover_rate=.80,mutation_rate=.15,stagnation_limit=150))
    if method=='VNS':return run_variable_neighborhood_search(p,utilities,profile,days,seed,VNSConfig(evaluation_budget=budget,k_max=6,local_sample_size=8,stagnation_limit=150))
    if method=='SA':return run_simulated_annealing(p,utilities,profile,days,seed,SAConfig(evaluation_budget=budget,initial_temperature=1.0,cooling_rate=.995,minimum_temperature=.0001,stagnation_limit=150))
    return run_greedy_utility_search(p,utilities,profile,days,seed,GreedyConfig(evaluation_budget=budget,candidate_node_limit=30,minimum_gain=1e-9,randomized_tie_breaking=True))
def result_row(result,exp,profile,days,size,budget,seed,method,variant):
    search=int(result.full_evaluations)
    init=getattr(result,'initialization_evaluations',None)
    # Initialization can involve constructor portfolio and caches not included in this counter.
    # Never label this as an audited equal total evaluation budget.
    total=(search+int(init)) if init is not None else None
    return dict(experiment=exp,profile=profile,days=days,size=size,budget=budget,seed=seed,method=method,variant=variant,utility=result.best_evaluation.experience_utility,feasible=result.best_evaluation.feasible,visited_pois=len(result.best_itinerary.selected_poi_ids()),travel_minutes=result.best_evaluation.travel_minutes,waiting_minutes=result.best_evaluation.waiting_minutes,search_evaluations_reported=search,initialization_evaluations_reported=init,total_evaluations_reported=total,search_runtime_ms=getattr(result,'search_runtime_ms',getattr(result,'runtime_ms',None)),total_runtime_ms=getattr(result,'total_runtime_ms',getattr(result,'runtime_ms',None)),evaluations_to_best=getattr(result,'evaluations_to_best',None),stop_reason=getattr(result,'stop_reason',''))
def holm(vals):
    order=np.argsort(vals);out=[1.]*len(vals);prev=0.
    for j,i in enumerate(order):prev=max(prev,min(1.,(len(vals)-j)*vals[i]));out[i]=prev
    return out
def summarize(out):
    path=out/'ALL_RUNS.csv'
    if not path.exists():return
    df=pd.read_csv(path);df=df[df['error'].isna() | (df['error']=='')].copy()
    if df.empty:return
    df['utility']=pd.to_numeric(df['utility'],errors='coerce')
    df['search_evaluations_reported']=pd.to_numeric(df['search_evaluations_reported'],errors='coerce')
    g=df.groupby(['experiment','profile','days','size','budget','method','variant'],dropna=False).agg(n=('utility','size'),mean_utility=('utility','mean'),sd_utility=('utility','std'),median_utility=('utility','median'),min_utility=('utility','min'),max_utility=('utility','max'),mean_search_evaluations=('search_evaluations_reported','mean'),mean_runtime_ms=('total_runtime_ms','mean')).reset_index()
    g.to_csv(out/'SUMMARY.csv',index=False,encoding='utf-8-sig')
    rows=[]
    for (exp,profile,days,size,budget),part in df.groupby(['experiment','profile','days','size','budget']):
        if exp not in ('MAIN','SMOKE','PILOT','BUDGET','SIZE'):continue
        pivot=part.pivot_table(index='seed',columns='method',values='utility',aggfunc='first')
        if 'LSV_GS' not in pivot:continue
        temp=[]
        for baseline in (m for m in METHODS if m!='LSV_GS'):
            if baseline not in pivot:continue
            pairs=pivot[['LSV_GS',baseline]].dropna();diff=(pairs['LSV_GS']-pairs[baseline]).to_numpy()
            if not len(diff):continue
            p=1. if np.allclose(diff,0) else float(stats.wilcoxon(diff,zero_method='wilcox').pvalue)
            temp.append(dict(experiment=exp,profile=profile,days=days,size=size,budget=budget,baseline=baseline,n=len(diff),mean_difference=float(diff.mean()),wins=int((diff>1e-10).sum()),ties=int((abs(diff)<=1e-10).sum()),losses=int((diff< -1e-10).sum()),p_raw=p))
        adj=holm([r['p_raw'] for r in temp])
        for r,p in zip(temp,adj):r['p_holm_within_scenario']=p;rows.append(r)
    if rows:pd.DataFrame(rows).to_csv(out/'PAIRED_TESTS.csv',index=False,encoding='utf-8-sig')
