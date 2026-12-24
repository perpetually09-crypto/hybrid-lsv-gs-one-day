"""Prespecified one-at-a-time changes around the paper's utility model."""
from contextlib import contextmanager
from unittest.mock import patch

SCENARIOS = {
    "REFERENCE": {},
    "PREFERENCE_LOW": {"weights": (0.40, 0.36, 0.24)},
    "PREFERENCE_HIGH": {"weights": (0.60, 0.24, 0.16)},
    "RATING_HIGH": {"weights": (0.50, 0.40, 0.10)},
    "POPULARITY_HIGH": {"weights": (0.50, 0.20, 0.30)},
    "PREFERENCES_COMPRESSED": {"preference_scale": 0.8},
    "PREFERENCES_STRETCHED": {"preference_scale": 1.2},
    "ORDER_WEAK": {"order": 0.05},
    "ORDER_STRONG": {"order": 0.15},
    "REPETITION_WEAK": {"repetition": 0.95},
    "REPETITION_STRONG": {"repetition": 0.85},
    "LANDMARK_STRONG_PROTECTION": {"landmark": 0.20},
    "LANDMARK_WEAK_PROTECTION": {"landmark": 0.50},
}


@contextmanager
def activate(scenario):
    from config import settings
    from experience import base_utility, model_m4

    if "weights" in scenario:
        weights = dict(zip(("preference", "rating", "popularity"), scenario["weights"]))
    else:
        weights = settings.UTILITY_WEIGHTS
    scale = scenario.get("preference_scale", 1.0)
    prefs = {
        p: {c: max(0.0, min(1.0, 0.5 + scale * (value - 0.5))) for c, value in choices.items()}
        for p, choices in settings.PROFILE_CATEGORY_PREFERENCES.items()
    } if scale != 1.0 else settings.PROFILE_CATEGORY_PREFERENCES
    with patch.multiple(base_utility, UTILITY_WEIGHTS=weights, PROFILE_CATEGORY_PREFERENCES=prefs):
        with patch.multiple(model_m4,
                            ORDER_SATURATION_RATE=scenario.get("order", settings.ORDER_SATURATION_RATE),
                            CATEGORY_REPETITION_RHO=scenario.get("repetition", settings.CATEGORY_REPETITION_RHO),
                            LANDMARK_LOSS_WEIGHT=scenario.get("landmark", settings.LANDMARK_LOSS_WEIGHT)):
            yield
