"""Five explicitly defined trajectory/neighborhood baselines, using the original evaluator.
Not claims of canonical published parameterizations. Search evaluations exclude constructor portfolio.
"""
from random import Random
from time import perf_counter
from collections import deque
from types import SimpleNamespace
from constructors.realistic import construct_portfolio
from core.evaluator import evaluate_itinerary
from baselines.vns.neighborhoods import generate_move, VNS_NEIGHBORHOODS

METHODS_EXTRA=('TS','ILS','HC','TA','LAHC')

def run_extra(problem, utilities, profile, days, seed, method, budget=500):
    if method not in METHODS_EXTRA:raise ValueError(method)
    rng=Random(seed); started=perf_counter()
    records=construct_portfolio(problem,utilities,profile,days,seeds_per_constructor=1)
    if not records:raise RuntimeError('Empty initialization portfolio')
    _,_,initial,_=rng.choice(records[:min(5,len(records))]);initial=initial.copy()
    init_eval=evaluate_itinerary(problem,initial,utilities)
    init_ms=(perf_counter()-started)*1000
    current=initial.copy();current_ev=init_eval;best=initial.copy();best_ev=init_eval
    search_start=perf_counter();evaluations=0;to_best=0;iteration=0;stale=0
    tabu=deque(maxlen=12);history=[init_eval.experience_utility]*30
    convergence=[dict(iteration=0,full_evaluations=0,best_utility=best_ev.experience_utility)]
    while evaluations<budget:
        iteration+=1
        # TS considers a batch; other methods consider one candidate at a time.
        batch=min(8 if method=='TS' else 1,budget-evaluations)
        candidates=[]
        for _ in range(batch):
            move=None
            for _attempt in range(8):
                neighborhood=rng.choice(VNS_NEIGHBORHOODS)
                move=generate_move(problem,current,neighborhood,rng)
                if move is not None:break
            if move is None:break
            ev=evaluate_itinerary(problem,move.itinerary,utilities);evaluations+=1
            if ev.feasible:
                signature=tuple(tuple(v.node_id for v in day.visits) for day in move.itinerary.days)
                candidates.append((ev.experience_utility,move.itinerary,ev,signature))
                if ev.experience_utility>best_ev.experience_utility+1e-10:
                    best=move.itinerary.copy();best_ev=ev;to_best=evaluations;stale=0
        stale+=1
        if candidates:
            if method=='TS':
                eligible=[c for c in candidates if c[3] not in tabu or c[0]>best_ev.experience_utility+1e-10]
                if eligible:
                    chosen=max(eligible,key=lambda c:c[0]);current=chosen[1];current_ev=chosen[2];tabu.append(chosen[3])
            else:
                c=candidates[0];value=c[0];old=current_ev.experience_utility
                accept=(method=='HC' and value>old+1e-10) or (method=='ILS' and value>=old-1e-10) or (method=='TA' and value>=old-(0.3*(1-evaluations/max(1,budget)))) or (method=='LAHC' and value>=min(old,history[iteration%len(history)])-1e-10)
                if accept:current=c[1];current_ev=c[2]
                if method=='LAHC':history[iteration%len(history)]=current_ev.experience_utility
        if method=='ILS' and stale>=40:
            # Perturb incumbent with 3 moves, evaluated and counted individually.
            current=best.copy();current_ev=best_ev
            for _ in range(min(3,budget-evaluations)):
                move=generate_move(problem,current,rng.choice(VNS_NEIGHBORHOODS),rng)
                if move is None:break
                ev=evaluate_itinerary(problem,move.itinerary,utilities);evaluations+=1
                if ev.feasible:current=move.itinerary;current_ev=ev
                if ev.feasible and ev.experience_utility>best_ev.experience_utility+1e-10:best=move.itinerary.copy();best_ev=ev;to_best=evaluations
            stale=0
        if evaluations%25==0 or evaluations==budget:
            convergence.append(dict(iteration=iteration,full_evaluations=evaluations,best_utility=best_ev.experience_utility))
    search_ms=(perf_counter()-search_start)*1000
    return SimpleNamespace(method_id=method,seed=seed,days=days,initial_itinerary=initial,initial_evaluation=init_eval,best_itinerary=best,best_evaluation=best_ev,initialization_evaluations=1,initialization_runtime_ms=init_ms,search_runtime_ms=search_ms,total_runtime_ms=(perf_counter()-started)*1000,full_evaluations=evaluations,evaluations_to_best=to_best,stop_reason='evaluation_budget_exhausted',convergence_rows=tuple(convergence))
