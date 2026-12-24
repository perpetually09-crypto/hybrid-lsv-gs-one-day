from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from config.settings import *
from core.models import TourismProblem,Itinerary,DayPlan
from experience.base_utility import UtilityRecord
from experience.model_m4 import realized_utility
@dataclass(frozen=True, slots=True)
class EvaluationResult:
    feasible:bool; experience_utility:float; landmark_utility:float; travel_minutes:float; waiting_minutes:float; transition_minutes:float; lunch_minutes:float; category_count:int; dominant_category_share:float; minimum_slack:float; violations:tuple[str,...]

def evaluate_day(p:TourismProblem,d:DayPlan,u:dict[int,UtilityRecord])->None:
    d.violations=[]; d.travel_minutes=d.waiting_minutes=d.visit_minutes=d.transition_minutes=d.lunch_break_minutes=d.experience_utility=d.landmark_utility=0.; cur=d.start_node; t=float(d.start_minute); prev=None; streak=0; meal=False; slacks=[]
    for pos,v in enumerate(d.visits,1):
        n=p.nodes[v.node_id]
        if not n.is_attraction:d.violations.append(f'Boundary node {v.node_id} used as attraction'); continue
        if v.duration not in n.allowed_durations():d.violations.append(f'Invalid duration at node {v.node_id}')
        tr=p.travel_time(cur,v.node_id); arr=t+tr; st=max(arr,float(n.opening_minute)); wait=st-arr; fin=st+v.duration; slack=n.closing_minute-fin
        streak=streak+1 if prev==n.category else 1
        val,dm,om,rm,lm=realized_utility(n,u[v.node_id],v.duration,pos,streak)
        v.arrival,v.start,v.finish,v.waiting,v.slack=arr,st,fin,wait,slack; v.base_utility=u[v.node_id].base_total; v.duration_multiplier,v.order_multiplier,v.repetition_multiplier,v.landmark_multiplier,v.realized_utility=dm,om,rm,lm,val
        d.travel_minutes+=tr; d.waiting_minutes+=wait; d.visit_minutes+=v.duration; d.experience_utility+=val; slacks.append(slack)
        if n.importance=='Landmark':d.landmark_utility+=val
        if (n.category=='Restaurants' or n.food) and st<LUNCH_WINDOW_END and fin>LUNCH_WINDOW_START:meal=True
        if fin>n.closing_minute+1e-9:d.violations.append(f'Node {v.node_id} closes before visit finishes')
        cur,t,prev=v.node_id,fin,n.category
        if pos<len(d.visits):t+=TRANSITION_BUFFER_MINUTES; d.transition_minutes+=TRANSITION_BUFFER_MINUTES
    if d.visits and not meal:t+=MIN_LUNCH_BREAK_MINUTES; d.lunch_break_minutes=MIN_LUNCH_BREAK_MINUTES; d.lunch_status='inserted_break'
    elif d.visits:d.lunch_status='satisfied_by_food_visit'
    d.travel_minutes+=p.travel_time(cur,d.end_node); finish=t+p.travel_time(cur,d.end_node); d.unused_minutes=d.end_minute-finish
    if finish>d.end_minute+1e-9:d.violations.append(f'Day {d.day_index} exceeds daily end time')
    d.feasible=not d.violations

def _evaluate_fixed_boundaries(p:TourismProblem,it:Itinerary,u:dict[int,UtilityRecord])->EvaluationResult:
    it.violations=[]; ids=it.selected_poi_ids(); dup=sorted(i for i,c in Counter(ids).items() if c>1)
    if dup:it.violations.append(f'Duplicate POIs: {dup}')
    min_slack=float('inf')
    for d in it.days:
        evaluate_day(p,d,u); it.violations.extend(d.violations)
        for v in d.visits:min_slack=min(min_slack,v.slack)
    it.experience_utility=sum(d.experience_utility for d in it.days); it.landmark_utility=sum(d.landmark_utility for d in it.days); it.travel_minutes=sum(d.travel_minutes for d in it.days); it.waiting_minutes=sum(d.waiting_minutes for d in it.days); it.feasible=not it.violations
    cats=Counter(p.nodes[i].category for i in ids); dom=max(cats.values())/len(ids) if ids else 0.0
    return EvaluationResult(it.feasible,it.experience_utility,it.landmark_utility,it.travel_minutes,it.waiting_minutes,sum(d.transition_minutes for d in it.days),sum(d.lunch_break_minutes for d in it.days),len(cats),dom,0.0 if min_slack==float('inf') else min_slack,tuple(it.violations))


def evaluate_itinerary(p: TourismProblem, it: Itinerary, u: dict[int, UtilityRecord]) -> EvaluationResult:
    """Evaluate the one-day itinerary under the original fixed-depot constraints."""
    if len(it.days) != 1:
        raise ValueError("This replication uses one-day itineraries.")
    return _evaluate_fixed_boundaries(p, it, u)
