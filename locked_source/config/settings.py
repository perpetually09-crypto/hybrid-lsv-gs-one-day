from __future__ import annotations
from dataclasses import dataclass
from typing import Final

DATASET_FILENAME: Final[str] = "Itinerary_One_Day_Data.xlsx"
AVERAGE_SPEED_KMH: Final[float] = 50.0
TRANSITION_BUFFER_MINUTES: Final[int] = 5
LUNCH_WINDOW_START: Final[int] = 12 * 60
LUNCH_WINDOW_END: Final[int] = 14 * 60
MIN_LUNCH_BREAK_MINUTES: Final[int] = 45
LANDMARK_LOSS_WEIGHT: Final[float] = 0.35
ORDER_FREE_VISITS: Final[int] = 5
ORDER_SATURATION_RATE: Final[float] = 0.10
CATEGORY_REPETITION_RHO: Final[float] = 0.90
MIN_DURATION_MULTIPLIER: Final[float] = 0.60
UTILITY_WEIGHTS: Final[dict[str, float]] = {"preference":0.50,"rating":0.30,"popularity":0.20}
PROFILE_CATEGORY_PREFERENCES: Final[dict[str, dict[str, float]]] = {
"Heritage":{"Historical Temples and Ancient Sites":1.00,"Cultural attractions":0.90,"Museum":0.85,"Market":0.45,"OTOP / Community":0.50,"Restaurants":0.35,"Recreation and Leisure Areas":0.30},
"Religious":{"Historical Temples and Ancient Sites":1.00,"Cultural attractions":0.70,"Museum":0.55,"Market":0.35,"OTOP / Community":0.40,"Restaurants":0.30,"Recreation and Leisure Areas":0.25},
"Food & Community":{"Restaurants":1.00,"Market":0.95,"OTOP / Community":0.95,"Cultural attractions":0.55,"Museum":0.35,"Historical Temples and Ancient Sites":0.40,"Recreation and Leisure Areas":0.45},
"Recreation":{"Recreation and Leisure Areas":1.00,"Restaurants":0.65,"Market":0.60,"OTOP / Community":0.60,"Cultural attractions":0.55,"Museum":0.35,"Historical Temples and Ancient Sites":0.35},
"Balanced":{"Historical Temples and Ancient Sites":0.75,"Restaurants":0.75,"OTOP / Community":0.75,"Recreation and Leisure Areas":0.75,"Cultural attractions":0.75,"Market":0.75,"Museum":0.75},}
RECOMMENDED_DURATION_BY_CURVE: Final[dict[str,int]] = {"Temple":25,"Temple_Landmark":45,"Ancient Sites":25,"Ancient Sites_Landmark":45,"Restaurants":45,"OTOP / Community":25,"Recreation and Leisure Areas":25,"Cultural attractions":30,"Market":40,"Museum":45}
@dataclass(frozen=True, slots=True)
class DayBoundary:
    start_node:int; end_node:int; start_minute:int=8*60; end_minute:int=18*60
SCENARIO_BOUNDARIES: Final[dict[int, tuple[DayBoundary, ...]]] = {1: (DayBoundary(1, 1),)}
