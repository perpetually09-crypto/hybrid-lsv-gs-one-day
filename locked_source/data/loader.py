"""Read the coded one-day study inputs from the two workbook sheets."""
from __future__ import annotations

from pathlib import Path

from config.settings import AVERAGE_SPEED_KMH
from core.models import POI, TourismProblem
from data.xlsx_reader import read_sheet


def excel_time_to_minute(value: object) -> int:
    if isinstance(value, str) and ":" in value:
        hour, minute = value.strip().split(":", 1)
        return int(hour) * 60 + int(minute)
    numeric = float(value)
    return int(round(numeric * 1440)) if 0 <= numeric <= 1.1 else int(round(numeric))


def load_problem(path: str | Path) -> TourismProblem:
    path = Path(path)
    header, *rows = read_sheet(path, "POI_Master").rows
    nodes = {}
    for row in rows:
        if not row or row[0] is None:
            continue
        record = dict(zip(header, row))
        node = POI(
            node_id=int(record["Node_ID"]),
            category=str(record["Category"]).strip(),
            importance=str(record["Importance"]).strip(),
            utility_curve=str(record["Utility_Curve"]).strip(),
            food=bool(int(record["Food"] or 0)),
            cultural=bool(int(record["Cultural"] or 0)),
            location_code=str(record["Location_Code"]).strip(),
            google_reviews=int(record["Review_Count"] or 0),
            google_rating=float(record["Rating"] or 0),
            opening_minute=excel_time_to_minute(record["Opening_Time"]),
            closing_minute=excel_time_to_minute(record["Closing_Time"]),
            duration_min=int(record["Min_Visit_Minutes"] or 0),
            duration_max=int(record["Max_Visit_Minutes"] or 0),
            duration_step=int(record["Visit_Step_Minutes"] or 0),
        )
        nodes[node.node_id] = node

    matrix = read_sheet(path, "Distance_Matrix").rows
    destinations = [int(value) for value in matrix[0][2:] if value is not None]
    distances = {
        (int(row[0]), destination): float(value)
        for row in matrix[2:]
        if row and row[0] is not None
        for destination, value in zip(destinations, row[2:])
    }
    expected = {(origin, destination) for origin in nodes for destination in nodes}
    if set(distances) != expected:
        raise ValueError("Distance_Matrix does not cover every pair of retained nodes.")
    travel = {edge: km / AVERAGE_SPEED_KMH * 60 for edge, km in distances.items()}
    return TourismProblem(path, nodes, distances, travel)
