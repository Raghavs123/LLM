"""Load and check the question set (questions.jsonl: one JSON object per line)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

LEVELS = ("easy", "hard")


@dataclass(frozen=True)
class Case:
    id: str
    level: str  # "easy" or "hard": the label WE wrote, used only for analysis, never by the router
    category: str  # fact | definition | rewrite | math | code | compare
    question: str
    reference: str


def load_cases(path: Path | str) -> list[Case]:
    cases, seen = [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        missing = {"id", "level", "question", "reference"} - raw.keys()
        if missing:
            raise ValueError(f"{path}:{n}: missing {sorted(missing)}")
        if raw["level"] not in LEVELS:
            raise ValueError(f"{path}:{n}: level must be easy or hard, got {raw['level']!r}")
        if raw["id"] in seen:
            raise ValueError(f"{path}:{n}: duplicate id {raw['id']}")
        seen.add(raw["id"])
        cases.append(
            Case(
                id=raw["id"],
                level=raw["level"],
                category=raw.get("category", ""),
                question=raw["question"].strip(),
                reference=raw["reference"].strip(),
            )
        )
    return cases
