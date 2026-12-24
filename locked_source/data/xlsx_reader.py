from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
import re
import zipfile

_NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
_NS = {"m": _NS_MAIN, "r": _NS_REL, "pr": _NS_PKG_REL}

_CELL_RE = re.compile(r"([A-Z]+)(\d+)")

@dataclass(frozen=True, slots=True)
class SheetData:
    name: str
    rows: list[list[Any]]

def _column_index(cell_ref: str) -> int:
    match = _CELL_RE.fullmatch(cell_ref)
    if not match:
        raise ValueError(f"Invalid Excel cell reference: {cell_ref}")
    letters = match.group(1)
    index = 0
    for char in letters:
        index = index * 26 + (ord(char) - ord("A") + 1)
    return index - 1

def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    values: list[str] = []
    for item in root.findall("m:si", _NS):
        parts = [node.text or "" for node in item.findall(".//m:t", _NS)]
        values.append("".join(parts))
    return values

def _sheet_targets(archive: zipfile.ZipFile) -> dict[str, str]:
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    relationship_targets: dict[str, str] = {}
    for rel in relationships.findall("pr:Relationship", _NS):
        relationship_targets[rel.attrib["Id"]] = rel.attrib["Target"]

    result: dict[str, str] = {}
    sheets = workbook.find("m:sheets", _NS)
    if sheets is None:
        return result
    for sheet in sheets.findall("m:sheet", _NS):
        name = sheet.attrib["name"]
        rel_id = sheet.attrib[f"{{{_NS_REL}}}id"]
        target = relationship_targets[rel_id].lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target
        result[name] = target
    return result

def _parse_cell(cell: ET.Element, shared: list[str]) -> Any:
    cell_type = cell.attrib.get("t")
    value_node = cell.find("m:v", _NS)
    if cell_type == "inlineStr":
        inline = cell.find("m:is", _NS)
        if inline is None:
            return None
        return "".join((node.text or "") for node in inline.findall(".//m:t", _NS))
    if value_node is None or value_node.text is None:
        return None
    raw = value_node.text
    if cell_type == "s":
        return shared[int(raw)]
    if cell_type == "b":
        return raw == "1"
    if cell_type in {"str", "e"}:
        return raw
    try:
        number = float(raw)
    except ValueError:
        return raw
    return int(number) if number.is_integer() else number

def read_sheet(path: str | Path, sheet_name: str) -> SheetData:
    workbook_path = Path(path)
    if not workbook_path.exists():
        raise FileNotFoundError(workbook_path)
    with zipfile.ZipFile(workbook_path) as archive:
        shared = _shared_strings(archive)
        targets = _sheet_targets(archive)
        if sheet_name not in targets:
            available = ", ".join(targets)
            raise KeyError(f"Sheet {sheet_name!r} not found. Available: {available}")
        root = ET.fromstring(archive.read(targets[sheet_name]))
        result: list[list[Any]] = []
        for row in root.findall(".//m:sheetData/m:row", _NS):
            cells: dict[int, Any] = {}
            max_col = -1
            for cell in row.findall("m:c", _NS):
                ref = cell.attrib["r"]
                col = _column_index(ref)
                cells[col] = _parse_cell(cell, shared)
                max_col = max(max_col, col)
            result.append([cells.get(i) for i in range(max_col + 1)])
        width = max((len(row) for row in result), default=0)
        normalized = [row + [None] * (width - len(row)) for row in result]
        return SheetData(sheet_name, normalized)
