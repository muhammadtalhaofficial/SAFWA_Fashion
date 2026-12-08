"""Stream rows out of an .xlsx file with the standard library only.

Windows Application Control blocks pandas and openpyxl here, so the workbook is read
directly: an .xlsx is a zip of XML parts. Worksheets are parsed with a pull parser
(constant memory) and shared strings are resolved.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Iterator
from xml.etree import ElementTree as ET

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _col(ref: str) -> str:
    """'H23' -> 'H'."""
    i = 0
    while i < len(ref) and not ref[i].isdigit():
        i += 1
    return ref[:i]


def _shared_strings(zf: zipfile.ZipFile) -> list[str]:
    try:
        data = zf.read("xl/sharedStrings.xml")
    except KeyError:
        return []
    out: list[str] = []
    for _, el in ET.iterparse(io.BytesIO(data), events=("end",)):
        if el.tag == f"{NS}si":
            out.append("".join(t.text or "" for t in el.iter(f"{NS}t")))
            el.clear()
    return out


def _sheets(zf: zipfile.ZipFile) -> list[str]:
    names = [n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")]
    return sorted(names, key=lambda s: int("".join(c for c in s if c.isdigit()) or 0))


def _rows(zf: zipfile.ZipFile, part: str, shared: list[str]) -> Iterator[dict[str, str]]:
    with zf.open(part) as fh:
        row: dict[str, str] = {}
        ref = typ = None
        for event, el in ET.iterparse(fh, events=("start", "end")):
            tag = el.tag
            if event == "start":
                if tag == f"{NS}c":
                    ref, typ = el.get("r") or "", el.get("t")
                continue
            if tag == f"{NS}v" and ref is not None:
                val = el.text or ""
                if typ == "s":
                    try:
                        val = shared[int(val)]
                    except (ValueError, IndexError):
                        val = ""
                row[_col(ref)] = val
            elif tag == f"{NS}t" and typ == "inlineStr" and ref is not None:
                row[_col(ref)] = el.text or ""
            elif tag == f"{NS}c":
                ref = typ = None
                el.clear()
            elif tag == f"{NS}row":
                yield row
                row = {}
                el.clear()


def iter_records(path: Path) -> Iterator[tuple[str, dict[str, str]]]:
    """Yield (sheet part, {header name: value}) for every data row of every sheet.
    The first row of each sheet is its header."""
    with zipfile.ZipFile(path) as zf:
        shared = _shared_strings(zf)
        for part in _sheets(zf):
            header: dict[str, str] | None = None
            for row in _rows(zf, part, shared):
                if header is None:
                    header = {letter: name.strip() for letter, name in row.items()}
                    continue
                yield part, {name: (row.get(letter) or "") for letter, name in header.items()}
