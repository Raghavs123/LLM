from llmrouter import judge_check
from llmrouter.store import JsonStore


def test_store_round_trip_and_lf_endings(tmp_path):
    s = JsonStore(tmp_path / "x.json")
    s.put("a", {"n": 1})
    assert JsonStore(tmp_path / "x.json").get("a") == {"n": 1}
    assert b"\r\n" not in (tmp_path / "x.json").read_bytes()
    assert not (tmp_path / "x.json.tmp").exists()


def test_judge_sample_is_half_easy_half_hard(experiment, cases):
    experiment.run_strategy("small-only", cases)
    experiment.run_strategy("big-only", cases)
    rows = judge_check.sample(experiment.dir, cases, "v1", n=10, seed=1)
    levels = [r["id"][0] for r in rows]
    assert len(rows) == 10 and levels.count("e") == 5 and levels.count("h") == 5
    assert all(r["human"] is None for r in rows)


def test_agreement_counts_disagreements(tmp_path):
    rows = [
        {"id": "a", "model": "m", "judge": "CORRECT", "human": True, "note": ""},
        {"id": "b", "model": "m", "judge": "CORRECT", "human": False, "note": "wrong number"},
        {"id": "c", "model": "m", "judge": "INCORRECT", "human": False, "note": ""},
        {"id": "d", "model": "m", "judge": "INCORRECT", "human": None, "note": ""},
    ]
    path = tmp_path / "check.jsonl"
    judge_check.write_rows(path, rows)
    result = judge_check.agreement(judge_check.read_rows(path))
    assert (result["labelled"], result["agree"], result["disagree"]) == (3, 2, 1)
    assert result["verdict"].startswith("OK")
