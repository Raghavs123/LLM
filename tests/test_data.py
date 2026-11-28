import json

import pytest

from llmrouter.data import load_cases
from tests.conftest import ROOT


def test_question_set_has_20_easy_and_20_hard(cases):
    assert len(cases) == 40
    assert sum(c.level == "easy" for c in cases) == 20
    assert sum(c.level == "hard" for c in cases) == 20


def test_every_question_has_a_reference_and_unique_id(cases):
    assert all(c.question and c.reference for c in cases)
    assert len({c.id for c in cases}) == len(cases)


def test_holdout_does_not_repeat_test_questions(cases):
    holdout = load_cases(ROOT / "holdout_questions.jsonl")
    assert len(holdout) == 20
    assert not {c.question for c in holdout} & {c.question for c in cases}


def test_bad_level_is_rejected(tmp_path):
    bad = tmp_path / "q.jsonl"
    bad.write_text(json.dumps({"id": "a", "level": "medium", "question": "q", "reference": "r"}))
    with pytest.raises(ValueError, match="level"):
        load_cases(bad)


def test_duplicate_id_is_rejected(tmp_path):
    row = json.dumps({"id": "a", "level": "easy", "question": "q", "reference": "r"})
    bad = tmp_path / "q.jsonl"
    bad.write_text(row + "\n" + row + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(bad)
