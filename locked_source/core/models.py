from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

@dataclass(frozen=True, slots=True)
class POI:
    node_id:int; category:str; importance:str; utility_curve:str; food:bool; cultural:bool; location_code:str; google_reviews:int; google_rating:float; opening_minute:int; closing_minute:int; duration_min:int; duration_max:int; duration_step:int
    @property
    def is_attraction(self)->bool: return self.category != "Depot"
    def allowed_durations(self)->tuple[int,...]:
        return (0,) if not self.is_attraction else tuple(range(self.duration_min,self.duration_max+1,self.duration_step))

@dataclass(frozen=True, slots=True)
class TourismProblem:
    dataset_path:Path; nodes:dict[int,POI]; distance_km:dict[tuple[int,int],float]; travel_minutes:dict[tuple[int,int],float]
    @property
    def attraction_ids(self): return tuple(i for i,n in self.nodes.items() if n.is_attraction)
    @property
    def depot_ids(self): return tuple(i for i,n in self.nodes.items() if n.category=='Depot')
    def distance(self,i:int,j:int)->float: return self.distance_km[(i,j)]
    def travel_time(self,i:int,j:int)->float: return self.travel_minutes[(i,j)]

@dataclass(slots=True)
class Visit:
    node_id:int; duration:int; arrival:float=0.; start:float=0.; finish:float=0.; waiting:float=0.; slack:float=0.; base_utility:float=0.; duration_multiplier:float=1.; order_multiplier:float=1.; repetition_multiplier:float=1.; landmark_multiplier:float=1.; realized_utility:float=0.

@dataclass(slots=True)
class DayPlan:
    day_index:int; start_node:int; end_node:int; start_minute:int; end_minute:int; visits:list[Visit]=field(default_factory=list); travel_minutes:float=0.; waiting_minutes:float=0.; visit_minutes:float=0.; transition_minutes:float=0.; lunch_break_minutes:float=0.; lunch_status:str='not_applicable'; unused_minutes:float=0.; experience_utility:float=0.; landmark_utility:float=0.; feasible:bool=True; violations:list[str]=field(default_factory=list)

@dataclass(slots=True)
class Itinerary:
    profile:str; days:list[DayPlan]; experience_utility:float=0.; landmark_utility:float=0.; travel_minutes:float=0.; waiting_minutes:float=0.; feasible:bool=True; violations:list[str]=field(default_factory=list)
    def selected_poi_ids(self)->list[int]: return [v.node_id for d in self.days for v in d.visits]
    def copy(self)->'Itinerary':
        return Itinerary(self.profile,[DayPlan(d.day_index,d.start_node,d.end_node,d.start_minute,d.end_minute,[Visit(v.node_id,v.duration) for v in d.visits]) for d in self.days])
    def signature(self)->tuple: return tuple((d.day_index,d.start_node,d.end_node,tuple((v.node_id,v.duration) for v in d.visits)) for d in self.days)
