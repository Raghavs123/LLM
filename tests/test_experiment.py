import pytest

from llmrouter.experiment import (
    STRATEGIES,
    Experiment,
    cost_usd,
    oracle,
    routing_confusion,
    summarize,
)
from llmrouter.llm import build_models


def test_baselines_with_the_fake_models(experiment, cases):
    small = summarize("small-only", experiment.run_strategy("small-only", cases))
    big = summarize("big-only", experiment.run_strategy("big-only", cases))
    # fake-small knows only the easy answers, fake-big knows all of them
    assert (small["correct"], big["correct"]) == (20, 40)
    assert (small["big_share"], big["big_share"]) == (0.0, 1.0)
    assert small["avg_latency_s"] == 0.2 and big["avg_latency_s"] == 1.0


def test_router_latency_includes_routing_time(experiment, cases):
    recs = experiment.run_strategy("router-v1", cases)
    for r in recs:
        assert r["latency_s"] == pytest.approx(r["route_s"] + r["answer_s"], abs=1e-3)
        assert r["route_tokens"][0] > 0  # the classifier was really called


def test_rerun_skips_finished_work(experiment, cases):
    experiment.run_strategy("router-v1", cases)
    calls = experiment.calls_made
    experiment.run_strategy("router-v1", cases)
    assert experiment.calls_made == calls  # nothing new was paid for


def test_strategies_share_cached_answers(experiment, cases):
    experiment.run_strategy("small-only", cases)
    experiment.run_strategy("big-only", cases)
    before = experiment.calls_made
    experiment.run_strategy("router-v1", cases)
    # only the 40 classifier calls are new: answers and verdicts were already cached
    assert experiment.calls_made - before == len(cases)


def test_results_survive_a_new_process(experiment, cases, fake_settings, tmp_path):
    experiment.run_strategy("small-only", cases[:5])
    fresh = Experiment(
        build_models(fake_settings, cases), tmp_path / "results" / "fake", log=lambda _m: None
    )
    fresh.run_strategy("small-only", cases[:5])
    assert fresh.calls_made == 0


def test_rules_router_skips_the_classifier_for_obvious_hard_questions(experiment, cases):
    recs = experiment.run_strategy("router-rules", cases)
    ruled = [r for r in recs if r["rule"]]
    assert ruled and all(r["role"] == "big" and r["route_tokens"] == [0, 0] for r in ruled)


def test_oracle_is_never_worse_than_either_baseline(experiment, cases):
    small = experiment.run_strategy("small-only", cases)
    big = experiment.run_strategy("big-only", cases)
    best = summarize("oracle", oracle(small, big))
    assert best["correct"] >= max(summarize("s", small)["correct"], summarize("b", big)["correct"])
    assert best["avg_latency_s"] <= summarize("b", big)["avg_latency_s"]


def test_confusion_counts_add_up(experiment, cases):
    recs = experiment.run_strategy("router-v1", cases)
    assert sum(routing_confusion(recs).values()) == len(cases)


def test_cost_uses_role_prices():
    rec = {"role": "big", "route_tokens": [0, 0], "answer_tokens": [1_000_000, 0]}
    assert cost_usd([rec]) == pytest.approx(4.00)
    rec = {"role": "small", "route_tokens": [1_000_000, 0], "answer_tokens": [0, 1_000_000]}
    assert cost_usd([rec]) == pytest.approx(0.10 + 0.50)


def test_unknown_strategy_is_rejected(experiment, cases):
    with pytest.raises(ValueError):
        experiment.run_strategy("router-v9", cases)
    assert "router-v1" in STRATEGIES
