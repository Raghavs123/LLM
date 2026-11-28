"""The measurement: run each strategy over the same questions and compare.

Strategies
  small-only    every question -> small model
  big-only      every question -> big model
  router-v1     small model classifies (brief's prompt), then the chosen model answers
  router-v2     same, with the few-shot classifier prompt
  router-rules  regex rule first (no model call), classifier v1 for the rest

Latency of one question = routing time + answer time (judge time is NOT latency: in real
use there is no judge). All model calls go through three caches in results/<provider>/:
  answers.json     model + question -> answer      (shared by every strategy)
  routes-<v>.json  classifier label per question
  verdicts-<v>.json judge verdict per (answering model, question)
so 'router' reuses the answers 'small-only' and 'big-only' already paid for, and a
crashed or rate-limited run resumes where it stopped. With greedy decoding (local
models) a repeated call would return the same text, so reuse changes nothing but cost.
Each strategy's per-question results are also saved: strategy-<name>__judge-<v>.json.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from pathlib import Path

from llmrouter.data import Case
from llmrouter.judge import judge
from llmrouter.llm.base import ChatModel
from llmrouter.prompts import ANSWER_SYSTEM
from llmrouter.routing import classify, rule_route
from llmrouter.store import JsonStore

STRATEGIES = ("small-only", "big-only", "router-v1", "router-v2", "router-rules")

# ASSUMED prices (USD per million tokens) used only for the cost column: what the same
# token counts would cost at Claude Haiku 5.5 (small) and Claude Opus 5.5 (big) list prices,
# as cached on 3 Nov 2026. Local Qwen tokens are not Claude tokens, so this is a rough guide.
PRICES = {"small": (0.10, 0.50), "big": (4.00, 20.00)}


class Experiment:
    def __init__(
        self,
        models: dict[str, ChatModel],
        results_dir: Path,
        *,
        max_answer_tokens: int = 384,
        sleep_s: float = 0.0,
        log: Callable[[str], None] = print,
    ) -> None:
        self.models = models
        self.dir = Path(results_dir)
        self.max_answer_tokens = max_answer_tokens
        self.sleep_s = sleep_s
        self.log = log
        self.answers = JsonStore(self.dir / "answers.json")
        self._stores: dict[str, JsonStore] = {}
        self.calls_made = 0  # real model calls in this process (cache hits not counted)

    # ---------------------------------------------------------------- cached model calls
    def _pause(self) -> None:
        self.calls_made += 1
        if self.sleep_s:
            time.sleep(self.sleep_s)  # free-tier rate limit; not part of measured latency

    def answer(self, role: str, case: Case) -> dict:
        model = self.models[role]
        key = f"{model.name}::{case.id}"
        if key not in self.answers:
            messages = [
                {"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user", "content": case.question},
            ]
            r = model.chat(messages, max_tokens=self.max_answer_tokens)
            self.answers.put(
                key,
                {
                    "text": r.text,
                    "seconds": round(r.seconds, 4),
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "finish": r.finish,
                },
            )
            self.log(f"  answer {role:5s} {case.id}  {r.seconds:6.2f}s  {r.output_tokens} tokens")
            self._pause()
        return self.answers.get(key)

    def route(self, case: Case, version: str) -> dict:
        if version == "rules":
            hit = rule_route(case.question)
            if hit:
                return {
                    "label": hit.label,
                    "role": hit.role,
                    "raw": "",
                    "rule": True,
                    "seconds": round(hit.seconds, 6),
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            version = "v1"
        store = self._store(f"routes-{version}.json")
        key = f"{self.models['small'].name}::{case.id}"
        if key not in store:
            r = classify(self.models["small"], case.question, version)
            store.put(
                key,
                {
                    "label": r.label,
                    "role": r.role,
                    "raw": r.raw,
                    "rule": False,
                    "seconds": round(r.seconds, 4),
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                },
            )
            self.log(f"  route  {version}   {case.id}  {r.seconds:6.2f}s  -> {r.label}")
            self._pause()
        return store.get(key)

    def verdict(self, role: str, case: Case, version: str) -> dict:
        ans = self.answer(role, case)
        store = self._store(f"verdicts-{version}.json")
        key = f"{self.models['judge'].name}::{self.models[role].name}::{case.id}"
        if key not in store:
            v = judge(self.models["judge"], case.question, case.reference, ans["text"], version)
            store.put(
                key,
                {
                    "correct": v.correct,
                    "parsed": v.parsed,
                    "raw": v.raw,
                    "seconds": round(v.seconds, 4),
                },
            )
            self.log(f"  judge  {version}   {case.id}  {role:5s} -> {v.raw!r}")
            self._pause()
        return store.get(key)

    def _store(self, name: str) -> JsonStore:
        if name not in self._stores:
            self._stores[name] = JsonStore(self.dir / name)
        return self._stores[name]

    # ---------------------------------------------------------------- strategies
    def run_strategy(self, name: str, cases: list[Case], judge_version: str = "v1") -> list[dict]:
        if name not in STRATEGIES:
            raise ValueError(f"unknown strategy {name!r}; choose from {STRATEGIES}")
        out = self._store(f"strategy-{name}__judge-{judge_version}.json")
        self.log(f"[{name}] judge {judge_version}: {len(out)}/{len(cases)} already done")
        for case in cases:
            if case.id in out:
                continue  # resume: this question is finished for this strategy
            if name == "small-only":
                route = {
                    "label": "-",
                    "role": "small",
                    "raw": "",
                    "rule": False,
                    "seconds": 0.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            elif name == "big-only":
                route = {
                    "label": "-",
                    "role": "big",
                    "raw": "",
                    "rule": False,
                    "seconds": 0.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            else:
                route = self.route(case, name.removeprefix("router-"))
            ans = self.answer(route["role"], case)
            ver = self.verdict(route["role"], case, judge_version)
            out.put(
                case.id,
                {
                    "id": case.id,
                    "level": case.level,
                    "category": case.category,
                    "label": route["label"],
                    "route_raw": route["raw"],
                    "rule": route["rule"],
                    "role": route["role"],
                    "model": self.models[route["role"]].name,
                    "route_s": route["seconds"],
                    "answer_s": ans["seconds"],
                    "latency_s": round(route["seconds"] + ans["seconds"], 4),
                    "correct": ver["correct"],
                    "judge_parsed": ver["parsed"],
                    "judge_raw": ver["raw"],
                    "finish": ans["finish"],
                    "route_tokens": [route["input_tokens"], route["output_tokens"]],
                    "answer_tokens": [ans["input_tokens"], ans["output_tokens"]],
                },
            )
        return [out.get(c.id) for c in cases]


# -------------------------------------------------------------------- summaries
def summarize(name: str, records: list[dict]) -> dict:
    n = len(records)
    lat = [r["latency_s"] for r in records]
    by_level = {
        lvl: sum(r["correct"] for r in records if r["level"] == lvl) for lvl in ("easy", "hard")
    }
    totals = {lvl: sum(r["level"] == lvl for r in records) for lvl in ("easy", "hard")}
    return {
        "strategy": name,
        "n": n,
        "correct": sum(r["correct"] for r in records),
        "accuracy": round(sum(r["correct"] for r in records) / n, 4) if n else 0.0,
        "easy_correct": f"{by_level['easy']}/{totals['easy']}",
        "hard_correct": f"{by_level['hard']}/{totals['hard']}",
        "avg_latency_s": round(statistics.fmean(lat), 2) if lat else 0.0,
        "median_latency_s": round(statistics.median(lat), 2) if lat else 0.0,
        "sent_to_big": sum(r["role"] == "big" for r in records),
        "big_share": round(sum(r["role"] == "big" for r in records) / n, 4) if n else 0.0,
        "avg_route_s": round(statistics.fmean(r["route_s"] for r in records), 3) if n else 0.0,
        "cost_usd_assumed": round(cost_usd(records), 5),
        "unparsed_verdicts": sum(not r["judge_parsed"] for r in records),
        "cut_off_answers": sum(r["finish"] != "stop" for r in records),
    }


def cost_usd(records: list[dict]) -> float:
    """ASSUMED cost: routing tokens at small prices + answer tokens at the answering role's."""
    total = 0.0
    for r in records:
        pin, pout = PRICES["small"]
        total += (r["route_tokens"][0] * pin + r["route_tokens"][1] * pout) / 1e6
        pin, pout = PRICES[r["role"]]
        total += (r["answer_tokens"][0] * pin + r["answer_tokens"][1] * pout) / 1e6
    return total


def oracle(small: list[dict], big: list[dict]) -> list[dict]:
    """A perfect router that KNOWS which answers are right: small if small was correct,
    else big. Not a real strategy (it needs the answers first); it is the upper bound."""
    out = []
    for s, b in zip(small, big, strict=True):
        pick = s if s["correct"] or not b["correct"] else b
        out.append({**pick, "label": "oracle", "route_s": 0.0})
    return out


def routing_confusion(records: list[dict]) -> dict:
    """How the router's choice compares with OUR easy/hard label (from questions.jsonl)."""
    m = {"easy->small": 0, "easy->big": 0, "hard->small": 0, "hard->big": 0}
    for r in records:
        m[f"{r['level']}->{r['role']}"] += 1
    return m
