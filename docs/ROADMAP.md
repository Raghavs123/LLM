# 3-day build roadmap (easy language)

Goal: build an **LLM router** and, more important, **measure it**. Easy questions go to a small,
fast model; hard ones go to a big, slow model. At the end you have one table that compares
"small only", "big only" and "router" on the same 40 questions, plus one improved router.

Think of a hospital front desk. A nurse (the small model) looks at each patient for a few
seconds: a small cut goes to the nurse's own table, a strange pain goes to the specialist
(the big model). The project asks: does the front desk save time **without** sending sick
people home?

Time needed: about 3 days of 4-6 hours. Most of day 2 is waiting for models to answer.
No GPU and no API key needed: the default models run on your own CPU.

```
llm-router/
├── questions.jsonl          40 test questions (20 easy, 20 hard) + reference answers
├── holdout_questions.jsonl  20 NEW questions, only to check the router's labels
├── router.py                the brief's entry point: runs the whole comparison
├── src/llmrouter/
│   ├── config.py            all settings (ROUTER_* environment variables / .env)
│   ├── data.py              load + check the question files
│   ├── prompts.py           every prompt, with a version name (v1, v2)
│   ├── llm/                 model clients: local (Qwen), fake (tests), anthropic, openai
│   ├── routing.py           THE ROUTER: small model says EASY or HARD (+ a regex rule)
│   ├── judge.py             THE JUDGE: big model says CORRECT or INCORRECT
│   ├── store.py             JSON files that make every run resumable
│   ├── experiment.py        THE COMPARISON: strategies, latency, oracle, cost
│   ├── judge_check.py       you check the judge by hand
│   ├── report.py            results -> reports/RESULTS_*.md
│   ├── cli.py, __main__.py  the `llmrouter` command
│   └── api.py               a small HTTP API (FastAPI)
├── tests/                   offline tests (fake model, no downloads)
├── scripts/                 record the demo, draw the GIF
├── results/local/           raw saved answers, labels and verdicts (the evidence)
├── reports/                 tables generated from results/
└── docs/                    this roadmap + demo.gif
```

---

## Day 1 - the parts (about 5 hours)

**1. Set up (30 min).** Make the folder, a virtual environment and `pyproject.toml`.
`pip install -e ".[dev,local]"`. Check: `python -c "import llmrouter"`.

**2. Settings (20 min) - `config.py`.** One `Settings` class reads `ROUTER_*` variables.
Why: you will switch between the local models, a fake model for tests and a real API without
touching code.

**3. The test set (60 min) - `questions.jsonl`.** 20 easy (8 facts, 6 definitions,
6 short rewrites) and 20 hard (8 multi-step maths, 6 code, 6 "compare/explain why").
Every line has a short reference answer. **Check every maths answer with Python** (we did:
for example the sum of the multiples of 3 or 5 up to 200 really is 9368). Write
`holdout_questions.jsonl` too: 20 different questions you never look at while tuning.

**4. Load the data (15 min) - `data.py`.** Reject a wrong level, a missing field or a
duplicate id early, with the line number.

**5. Model clients (60 min) - `llm/`.** One tiny interface: `chat(messages, max_tokens)`
returns text, token counts and seconds. Write the local client first (Hugging Face
`transformers`, greedy decoding so answers repeat exactly), then the fake one for tests.
The Anthropic and OpenAI-compatible clients are templates you run only if you have a key.

**6. Prompts (15 min) - `prompts.py`.** Copy the brief's classifier and judge prompts
word for word as `v1`. Rule: never edit a prompt in place, add `v2`. Saved results are
filed under the version, so old numbers stay valid.

**7. Router + judge (45 min) - `routing.py`, `judge.py`.** Parse the reply carefully:
the brief's `"INCORRECT" not in reply` counts an empty reply as CORRECT, so we only accept
a clear CORRECT and score anything else as wrong (and count how often it happens).

**8. Tests (30 min).** `pytest` - all offline with the fake model.

## Day 2 - the measurement (about 6 hours, mostly waiting)

**9. The runner (60 min) - `store.py`, `experiment.py`.** Three caches: answers per
(model, question), router labels, judge verdicts. So the router reuses answers the baselines
already paid for, and a crash or a free-tier limit only pauses the run.

**10. Run the baselines and router v1.** `llmrouter run`. On a laptop CPU this took about
an hour; with a free API tier use `ROUTER_SLEEP_S=4` and run it over two days if needed.

**11. Check the judge (30-60 min).** `llmrouter judge-sample` writes 10 verdicts to
`reports/judge_check_v1.jsonl`. Read each answer yourself and set `"human"` to true or false.
`llmrouter judge-check reports/judge_check_v1.jsonl`. More than 1 disagreement out of 10?
Write a stricter judge prompt `v2`. Better still, label all 80 answers in
`reports/review_labels.jsonl` and run `llmrouter judge-agree`: our 10-sample agreed 10/10, but the
full check found 8 mistakes in 80 (7 too lenient, all hiding in the hard answers).

## Day 3 - improve, explain, ship (about 5 hours)

**12. Look at the misroutes, and re-grade with judge v2.** `reports/RESULTS_judge-*.md` lists every question the router
sent the "wrong" way. Try ONE change: few-shot examples (`router-v2`) or a regex rule
(`router-rules`). Re-run it as a fourth row. Check it on `holdout_questions.jsonl` with
`llmrouter route-check`, because a change tuned on the same 40 questions looks better than
it is. Finally re-grade everything with the stricter judge:
`llmrouter run --judge-prompt v2 --strategies small-only big-only router-v1 router-v2 router-rules`
(only verdicts are new; with local models set `ROUTER_DTYPE=float32` for this judge-only run: reading
long prompts was ~5x faster in float32 than in bfloat16 on our CPU).

**13. Write the README** in the order of the checklist: one sentence + GIF, diagram, three
commands, results table with how you measured it, what failed (version history), what next.

**14. Ship.** API (`llmrouter serve`), CI (GitHub Actions runs the fake-model tests), demo
GIF (`scripts/record_demo.py` then `scripts/make_demo_gif.py`), push, pin the repo.

## What we measured

See the README results table and `reports/` - every number there comes from the files in
`results/local/`, and `llmrouter report` rebuilds the tables without calling any model.
