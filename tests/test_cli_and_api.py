import json

import pytest
from fastapi.testclient import TestClient

from llmrouter.api import create_app
from llmrouter.cli import main
from llmrouter.llm import build_models
from tests.conftest import ROOT


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ROUTER_PROVIDER", "fake")
    monkeypatch.setenv("ROUTER_QUESTIONS_PATH", str(ROOT / "questions.jsonl"))
    monkeypatch.setenv("ROUTER_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("ROUTER_REPORTS_DIR", str(tmp_path / "reports"))
    return tmp_path


def test_cli_run_writes_the_results_table(fake_env, capsys):
    assert main(["run"]) == 0
    out = capsys.readouterr().out
    assert "small-only" in out and "router-v1" in out and "oracle" in out
    table = (fake_env / "reports" / "RESULTS_judge-v1.md").read_text(encoding="utf-8")
    assert "| big-only | 40/40 |" in table
    summary = json.loads((fake_env / "reports" / "summary_judge-v1.json").read_text())
    assert [r["strategy"] for r in summary["rows"]] == ["small-only", "big-only", "router-v1"]


def test_cli_ask_prints_route_and_timing(fake_env, capsys):
    assert main(["ask", "Why is the sky blue?"]) == 0
    out = capsys.readouterr().out
    assert "HARD -> big model" in out and "routing" in out


def test_router_py_runs_the_comparison(fake_env, capsys):
    import runpy
    import sys

    argv = sys.argv
    sys.argv = ["router.py", "--strategies", "small-only"]
    try:
        with pytest.raises(SystemExit) as done:
            runpy.run_path(str(ROOT / "router.py"), run_name="__main__")
    finally:
        sys.argv = argv
    assert done.value.code == 0
    assert "small-only" in capsys.readouterr().out


def test_api_routes_easy_and_hard(fake_settings, cases):
    app = create_app(fake_settings, build_models(fake_settings, cases))
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        easy = client.post("/v1/ask", json={"question": "What is the capital of Australia?"})
        hard = client.post("/v1/ask", json={"question": "Why does ice float?", "router": "rules"})
        bad = client.post("/v1/ask", json={"question": ""})
    assert easy.json()["model"] == "fake-small" and easy.json()["answer"] == "Canberra."
    assert hard.json()["model"] == "fake-big" and hard.json()["rule"] is True
    assert bad.status_code == 422
