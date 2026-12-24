from __future__ import annotations
import math
from config.settings import *
from core.models import POI
from experience.base_utility import UtilityRecord

def recommended_duration(n:POI)->int:
    target=RECOMMENDED_DURATION_BY_CURVE.get(n.utility_curve,(n.duration_min+n.duration_max)//2); allowed=n.allowed_durations(); return min(allowed,key=lambda d:abs(d-target))
def duration_multiplier(n:POI,d:int)->float:
    rec=recommended_duration(n)
    if d>=rec or rec<=n.duration_min:return 1.0
    return MIN_DURATION_MULTIPLIER+(1-MIN_DURATION_MULTIPLIER)*(d-n.duration_min)/(rec-n.duration_min)
def order_multiplier(position:int)->float:return math.exp(-ORDER_SATURATION_RATE*max(0,position-ORDER_FREE_VISITS))
def repetition_multiplier(streak:int)->float:return CATEGORY_REPETITION_RHO**max(0,streak-1)
def landmark_multiplier(n:POI,context:float)->float:
    return 1-LANDMARK_LOSS_WEIGHT*(1-context) if n.importance=='Landmark' else context

def realized_utility(n:POI,u:UtilityRecord,d:int,position:int,streak:int)->tuple[float,float,float,float,float]:
    dm=duration_multiplier(n,d); om=order_multiplier(position); rm=repetition_multiplier(streak); context=om*rm; lm=landmark_multiplier(n,context); return u.base_total*dm*lm,dm,om,rm,(lm/context if context>0 else 1.0)
