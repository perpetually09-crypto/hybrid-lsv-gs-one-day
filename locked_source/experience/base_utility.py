from __future__ import annotations
from dataclasses import dataclass
import math
from config.settings import PROFILE_CATEGORY_PREFERENCES,UTILITY_WEIGHTS
from core.models import TourismProblem
@dataclass(frozen=True, slots=True)
class UtilityRecord:
    node_id:int; preference:float; rating:float; popularity:float; base_total:float

def _norm(x,lo,hi): return 1.0 if hi<=lo else (x-lo)/(hi-lo)
def build_profile_utilities(p:TourismProblem,profile:str)->dict[int,UtilityRecord]:
    nodes=[p.nodes[i] for i in p.attraction_ids]; ratings=[n.google_rating for n in nodes]; rev=[math.log1p(n.google_reviews) for n in nodes]; prefs=PROFILE_CATEGORY_PREFERENCES[profile]
    out={}
    for n in nodes:
        pr=prefs.get(n.category,0.0); ra=_norm(n.google_rating,min(ratings),max(ratings)); po=_norm(math.log1p(n.google_reviews),min(rev),max(rev)); total=UTILITY_WEIGHTS['preference']*pr+UTILITY_WEIGHTS['rating']*ra+UTILITY_WEIGHTS['popularity']*po; out[n.node_id]=UtilityRecord(n.node_id,pr,ra,po,total)
    return out
