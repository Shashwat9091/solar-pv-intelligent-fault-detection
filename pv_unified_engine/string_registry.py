"""
Static per-string metadata registry.

Identical in purpose to the one in pv_feature_engineering — reproduced
here so the unified engine is a self-contained package with no cross-
package import dependency. If both packages coexist in production,
load the registry once and pass it into both engines.

Load from the plant's as-built string schedule via from_csv().
The CSV must have columns: string_id, inverter_id, inverter_type, p_rated_w
(p_rated_w may be blank for Status rows).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional


@dataclass(frozen=True)
class StringMeta:
    string_id:     str
    inverter_id:   str
    inverter_type: str            # "Analog" | "Status"
    p_rated_w:     Optional[float]

    def __post_init__(self):
        if self.inverter_type not in ("Analog", "Status"):
            raise ValueError(
                f"Unknown inverter_type '{self.inverter_type}' for "
                f"string '{self.string_id}'."
            )
        if self.inverter_type == "Analog" and not self.p_rated_w:
            raise ValueError(
                f"Analog string '{self.string_id}' is missing p_rated_w."
            )


class StringRegistry:
    def __init__(self, strings: Iterable[StringMeta]):
        self._by_id: Dict[str, StringMeta] = {s.string_id: s for s in strings}

    def get(self, string_id: str) -> Optional[StringMeta]:
        return self._by_id.get(string_id)

    def all_ids(self) -> List[str]:
        return list(self._by_id.keys())

    def thea_ids(self) -> List[str]:
        return [s.string_id for s in self._by_id.values()
                if s.inverter_type == "Analog"]

    def delta_ids(self) -> List[str]:
        return [s.string_id for s in self._by_id.values()
                if s.inverter_type == "Status"]

    def __len__(self) -> int:
        return len(self._by_id)

    @classmethod
    def from_csv(cls, path: str) -> "StringRegistry":
        strings = []
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                p = row.get("p_rated_w", "").strip()
                strings.append(StringMeta(
                    string_id=row["string_id"].strip(),
                    inverter_id=row["inverter_id"].strip(),
                    inverter_type=row["inverter_type"].strip(),
                    p_rated_w=float(p) if p else None,
                ))
        return cls(strings)

    @classmethod
    def from_dicts(cls, rows: Iterable[dict]) -> "StringRegistry":
        return cls(StringMeta(**r) for r in rows)
