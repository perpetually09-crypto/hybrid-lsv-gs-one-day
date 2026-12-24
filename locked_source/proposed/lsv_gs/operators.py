from __future__ import annotations

from dataclasses import dataclass
from random import Random

from core.models import Itinerary, TourismProblem, Visit


MACRO_OPERATORS: tuple[str, ...] = (
    "BLOCK_RELOCATE",
    "SEGMENT_EXCHANGE",
    "MULTI_SWAP",
    "ELITE_BLOCK_INJECTION",
)


@dataclass(frozen=True, slots=True)
class MacroResult:
    itinerary: Itinerary
    operator: str
    strength: int
    description: str


def _nonempty_days(itinerary: Itinerary) -> list[int]:
    return [
        index
        for index, day in enumerate(itinerary.days)
        if day.visits
    ]


def _block_bounds(length: int, strength: int, rng: Random) -> tuple[int, int]:
    if length <= 1:
        return (0, length)
    max_block = min(length, max(2, strength + 1))
    block_length = rng.randint(2, max_block)
    start = rng.randint(0, length - block_length)
    return (start, start + block_length)


def block_relocate(
    itinerary: Itinerary,
    strength: int,
    rng: Random,
) -> MacroResult | None:
    child = itinerary.copy()
    visits = child.days[0].visits
    if len(visits) < 2:
        return None
    # Preserve the seed stream by retaining both singleton index draws.
    rng.randrange(1)
    start, end = _block_bounds(len(visits), strength, rng)
    block = visits[start:end]
    del visits[start:end]
    rng.randrange(1)
    position = rng.randrange(len(visits) + 1)
    visits[position:position] = block
    return MacroResult(
        child,
        "BLOCK_RELOCATE",
        strength,
        f"Move block of {len(block)} visits within the route",
    )


def segment_exchange(
    itinerary: Itinerary,
    strength: int,
    rng: Random,
) -> MacroResult | None:
    child = itinerary.copy()
    eligible = [
        index
        for index, day in enumerate(child.days)
        if len(day.visits) >= 4
    ]
    if not eligible:
        return None
    day_index = rng.choice(eligible)
    visits = child.days[day_index].visits
    split = len(visits) // 2
    left = visits[:split]
    right = visits[split:]
    child.days[day_index].visits = right + left
    return MacroResult(
        child,
        "SEGMENT_EXCHANGE",
        strength,
        f"Exchange two route halves within day {day_index + 1}",
    )


def multi_swap(
    itinerary: Itinerary,
    strength: int,
    rng: Random,
) -> MacroResult | None:
    child = itinerary.copy()
    locations = [
        (day_index, visit_index)
        for day_index, day in enumerate(child.days)
        for visit_index in range(len(day.visits))
    ]
    if len(locations) < 2:
        return None
    swap_count = min(max(2, strength + 1), len(locations) // 2)
    for _ in range(swap_count):
        first, second = rng.sample(locations, 2)
        d1, i1 = first
        d2, i2 = second
        child.days[d1].visits[i1], child.days[d2].visits[i2] = (
            child.days[d2].visits[i2],
            child.days[d1].visits[i1],
        )
    return MacroResult(
        child,
        "MULTI_SWAP",
        strength,
        f"Apply {swap_count} coordinated swaps",
    )


def elite_block_injection(
    receiver: Itinerary,
    donor: Itinerary,
    strength: int,
    rng: Random,
) -> MacroResult | None:
    child = receiver.copy()
    donor_days = [
        index
        for index, day in enumerate(donor.days)
        if len(day.visits) >= 2
    ]
    if not donor_days:
        return None

    donor_day = rng.choice(donor_days)
    start, end = _block_bounds(
        len(donor.days[donor_day].visits),
        strength,
        rng,
    )
    donor_block = donor.days[donor_day].visits[start:end]
    donor_ids = {visit.node_id for visit in donor_block}

    for day in child.days:
        day.visits = [
            visit for visit in day.visits
            if visit.node_id not in donor_ids
        ]

    target_day = min(donor_day, len(child.days) - 1)
    position = rng.randrange(
        len(child.days[target_day].visits) + 1
    )
    injected = [
        Visit(visit.node_id, visit.duration)
        for visit in donor_block
    ]
    child.days[target_day].visits[position:position] = injected
    return MacroResult(
        child,
        "ELITE_BLOCK_INJECTION",
        strength,
        (
            f"Inject elite block of {len(injected)} visits into "
            f"day {target_day + 1}"
        ),
    )


def apply_macro_operator(
    operator: str,
    problem: TourismProblem,
    receiver: Itinerary,
    donor: Itinerary,
    strength: int,
    rng: Random,
) -> MacroResult | None:
    del problem  # Reserved for future problem-aware structural operators.
    if operator == "BLOCK_RELOCATE":
        return block_relocate(receiver, strength, rng)
    if operator == "SEGMENT_EXCHANGE":
        return segment_exchange(receiver, strength, rng)
    if operator == "MULTI_SWAP":
        return multi_swap(receiver, strength, rng)
    if operator == "ELITE_BLOCK_INJECTION":
        return elite_block_injection(
            receiver,
            donor,
            strength,
            rng,
        )
    raise ValueError(f"Unknown macro operator: {operator}")
