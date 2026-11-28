from pathlib import Path

import pytest

from llmrouter.config import Settings
from llmrouter.data import load_cases
from llmrouter.llm import build_models

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def cases():
    return load_cases(ROOT / "questions.jsonl")


@pytest.fixture
def fake_settings(tmp_path):
    return Settings(
        provider="fake",
        questions_path=ROOT / "questions.jsonl",
        results_dir=tmp_path / "results",
        reports_dir=tmp_path / "reports",
        _env_file=None,
    )


@pytest.fixture
def experiment(fake_settings, cases, tmp_path):
    from llmrouter.experiment import Experiment  # imported here: day-1 tests run without it

    models = build_models(fake_settings, cases)
    return Experiment(models, tmp_path / "results" / "fake", log=lambda _m: None)
