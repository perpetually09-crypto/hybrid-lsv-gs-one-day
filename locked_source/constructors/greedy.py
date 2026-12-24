from __future__ import annotations
from random import Random
from config.settings import SCENARIO_BOUNDARIES
from core.models import TourismProblem,Itinerary,DayPlan,Visit
from core.evaluator import evaluate_itinerary
from experience.base_utility import UtilityRecord
from experience.model_m4 import recommended_duration

def empty_itinerary(profile:str,days:int)->Itinerary:
    return Itinerary(profile,[DayPlan(i+1,b.start_node,b.end_node,b.start_minute,b.end_minute) for i,b in enumerate(SCENARIO_BOUNDARIES[days])])
def construct_feasible(p:TourismProblem,u:dict[int,UtilityRecord],profile:str,days:int,seed:int=42)->Itinerary:
    rng=Random(seed); it=empty_itinerary(profile,days); current=evaluate_itinerary(p,it,u); remaining=set(p.attraction_ids)
    while remaining:
        best=None
        for node_id in sorted(remaining,key=lambda i:u[i].base_total,reverse=True)[:30]:
            dur=recommended_duration(p.nodes[node_id])
            for di,d in enumerate(it.days):
                for pos in range(len(d.visits)+1):
                    trial=it.copy(); trial.days[di].visits.insert(pos,Visit(node_id,dur)); r=evaluate_itinerary(p,trial,u)
                    if not r.feasible:continue
                    gain=r.experience_utility-current.experience_utility
                    if best is None or gain>best[0]:best=(gain,node_id,di,pos,dur,trial,r)
        if best is None or best[0]<=1e-9:break
        _,node_id,_,_,_,it,current=best; remaining.remove(node_id)
    return it
