"""Check the judge by hand: sample N verdicts, a person labels them, measure agreement.

  llmrouter judge-sample --judge v1 --n 10   -> reports/judge_check_v1.jsonl (human = null)
  (open the file, read each answer, set "human" to true/false and add a short "note")
  llmrouter judge-check reports/judge_check_v1.jsonl

Rule from the project brief: if you disagree with more than 1 of 10, make the judge
prompt stricter (a new version in prompts.py) and check again.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from llmrouter.data import Case
from llmrouter.store import JsonStore


def sample(
    results_dir: Path, cases: list[Case], version: str, n: int = 10, seed: int = 7
) -> list[dict]:
    by_id = {c.id: c for c in cases}
    verdicts = JsonStore(Path(results_dir) / f"verdicts-{version}.json").data
    answers = JsonStore(Path(results_dir) / "answers.json").data
    keys = sorted(verdicts)
    # half easy, half hard, so the check is not all trivial facts
    rng = random.Random(seed)
    easy = [k for k in keys if by_id[k.rsplit("::", 1)[1]].level == "easy"]
    hard = [k for k in keys if by_id[k.rsplit("::", 1)[1]].level == "hard"]
    picked = rng.sample(easy, min(n // 2, len(easy))) + rng.sample(hard, min(n - n // 2, len(hard)))
    rows = []
    for key in sorted(picked, key=lambda k: k.rsplit("::", 1)[1]):
        _judge, model, qid = key.split("::")
        case = by_id[qid]
        rows.append(
            {
                "key": key,
                "id": qid,
                "model": model,
                "question": case.question,
                "reference": case.reference,
                "answer": answers[f"{model}::{qid}"]["text"],
                "judge": "CORRECT" if verdicts[key]["correct"] else "INCORRECT",
                "human": None,
                "note": "",
            }
        )
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_bytes(text.encode("utf-8"))


def read_rows(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def agreement(rows: list[dict]) -> dict:
    labelled = [r for r in rows if r["human"] is not None]
    disagree = [r for r in labelled if r["human"] != (r["judge"] == "CORRECT")]
    return {
        "labelled": len(labelled),
        "agree": len(labelled) - len(disagree),
        "disagree": len(disagree),
        "disagreements": [
            {"id": r["id"], "model": r["model"], "judge": r["judge"], "note": r["note"]}
            for r in disagree
        ],
        "verdict": "OK (at most 1 disagreement)"
        if len(disagree) <= 1
        else "make the judge stricter",
    }


def compare_with_labels(
    results_dir: Path, labels: list[dict], version: str, judge_model: str
) -> dict:
    """Compare EVERY verdict of one judge version with labels written by a person.

    labels: rows with "key" = "<answering model>::<question id>" and "human" = true/false
    (reports/review_labels.jsonl). Too lenient = the judge said CORRECT for a wrong answer.
    """
    verdicts = JsonStore(Path(results_dir) / f"verdicts-{version}.json").data
    rows = []
    for lab in labels:
        v = verdicts.get(f"{judge_model}::{lab['key']}")
        if v is not None:
            rows.append((lab, v["correct"]))
    lenient = [lab["key"] for lab, ok in rows if ok and not lab["human"]]
    strict = [lab["key"] for lab, ok in rows if not ok and lab["human"]]
    n = len(rows)
    return {
        "judge": version,
        "compared": n,
        "agree": n - len(lenient) - len(strict),
        "agreement": round((n - len(lenient) - len(strict)) / n, 4) if n else 0.0,
        "too_lenient": lenient,
        "too_strict": strict,
    }
