# LLM Router

**Sends easy questions to a small, fast model and hard ones to a big model, and measures whether that really saves time and money
without losing answers.** Two open models run on a laptop CPU (no API key); a judge model grades every answer, and the judge
itself was checked by hand.

![demo](docs/demo.gif)

*(The GIF animates the real output of two `llmrouter ask` commands, saved by `scripts/record_demo.py`; it is not a screen
recording. It was recorded later, when the same laptop was about 4x slower than during the measured runs, so its timings are
longer than the ones in the table. It also shows the router's main weakness: "capital of Japan" was sent to the big model.)*

## How the parts connect

```mermaid
flowchart LR
    Q[Question] --> R{Router}
    R -- "regex rule: code / why / maths" --> B[Big model<br/>Qwen2.5-3B]
    R -- "small model says HARD" --> B
    R -- "small model says EASY" --> S[Small model<br/>Qwen2.5-0.5B]
    S --> A[Answer + timings]
    B --> A
    A -. "evaluation only" .-> J[Judge = big model<br/>CORRECT / INCORRECT vs reference]
    J --> T[reports/ table]
```

Every model call is cached in `results/local/` (answers, router labels, judge verdicts), so a crashed or rate-limited run resumes
where it stopped and `llmrouter report` rebuilds every table without calling a model.

## Run it (three commands)

```bash
pip install -e ".[local]"      # Python 3.11+; PyTorch CPU + transformers
python router.py               # downloads Qwen2.5-0.5B (~1 GB) + 3B (~6 GB) once, then runs small-only, big-only, router-v1
llmrouter report               # rebuilds reports/RESULTS_judge-v1.md from results/
```

No download? `llmrouter run --provider fake` runs the whole pipeline in seconds with an offline stand-in. Claude:
`ROUTER_PROVIDER=anthropic` (Haiku 5.5 small, Opus 5.5 big). Groq / Gemini / Ollama: `ROUTER_PROVIDER=openai` +
`ROUTER_OPENAI_BASE_URL` (see `.env.example`). Free API tiers: `ROUTER_SLEEP_S=4`.

## Results

40 questions (`questions.jsonl`: 20 easy facts/definitions/rewrites, 20 hard maths/code/"compare and explain why"), one run per
strategy, timed on 20 November 2026 (re-graded with judge v2 on 21 November) on an Intel Core i7-13620H laptop CPU (no GPU), Python 3.14.2, torch 2.15.0+cpu,
transformers 5.23.0, small = `Qwen/Qwen2.5-0.5B-Instruct`, big and judge = `Qwen/Qwen2.5-3B-Instruct`, answers in bfloat16, greedy
decoding, at most 384 answer tokens.

| Strategy | Accuracy (reviewer) | Judge v2 | Judge v1 | Avg latency | vs big-only | Sent to big model | Routing time | Cost vs big (assumed) |
|---|---|---|---|---|---|---|---|---|
| small-only | **29/40** | 29/40 | 32/40 | 6.32 s | -63% | 0% | 0.00 s | -95% |
| big-only | **32/40** | 35/40 | 35/40 | 17.15 s | - | 100% | 0.00 s | - |
| router-v1 | **32/40** | 32/40 | 35/40 | 16.07 s | -6% | 72% | 1.64 s | -21% |
| router-v2 | **31/40** | 31/40 | 33/40 | 15.66 s | -9% | 35% | 4.92 s | -52% |
| router-rules | **32/40** | 33/40 | 35/40 | 16.86 s | -2% | 82% | 1.10 s | -9% |
| oracle (upper bound) | 35/40 | - | - | 7.83 s | -54% | 15% | 0 s | -76% |

How it was measured:

* **Accuracy (reviewer)** = every one of the 80 different answers (40 per model) graded by a reviewer against the reference:
  `reports/review_labels.jsonl`. *The reviewer was the AI assistant that built this repo, not the author: re-check the labels
  before you quote them.* **Judge v1 / v2** = graded by the 3B model with the brief's prompt / the stricter prompt.
* **Latency** = routing time + answer time per question (judge time excluded), wall clock, one laptop. Every model is warmed up
  before timing. Expect other numbers on other hardware.
* **Cost (assumed)** = the measured token counts priced as if the small role were Claude Haiku 5.5 ($0.10 / $0.50 per million
  input/output tokens) and the big role Claude Opus 5.5 ($4 / $20), list prices of 3 Nov 2026. The local models cost nothing;
  this only compares strategies.
* **Oracle** = a perfect router that already knows (from the reviewer labels) which answers are right: small model if its
  answer is right, else big. Not a real strategy; it shows the best any router could do on these 40 questions.
* Full tables, every misroute and the run settings: `reports/RESULTS_judge-v2.md` and `reports/RESULTS_judge-v1.md`.

**In one sentence:** router v1 kept big-only quality (32/40 vs 32/40) but was only
6% faster; the few-shot router v2 lost 1 answer (31/40), sent only
35% of questions to the big model and cut the assumed cost by
52%, but its longer prompt took 4.9 s per routing decision on the CPU, which
cancelled most of the time it saved.

## Is the judge right? (we checked)

1. **The brief's check:** 10 random verdicts (5 easy, 5 hard), read by hand: `reports/judge_check_v1.jsonl`. 10/10 agreed, so by the
   brief's rule ("more than 1 of 10 wrong → make it stricter") nothing needed to change.
2. **The full check:** all 80 answers labelled, then compared with every verdict (`llmrouter judge-agree`): judge v1 agreed on
   **72/80**. 7 of its 8 mistakes were *lenient*: CORRECT for "50 minutes" when the answer is 5, for "−4%" and "a
   decrease of 40%" in the same answer, for a wrong bug diagnosis. The 10-sample missed them because they sit in the hard answers.
3. **Judge v2** (`prompts.py`) adds one rule per mistake seen: no final answer → wrong; two different answers → wrong; wrong reason
   when the question asks why → wrong; a rewrite must keep the meaning. **It made things worse: 65/80**
   (9 too lenient, 6 too strict). The 3B judge still passed the same wrong hard answers ("50 minutes",
   "−4% and −40%") and now failed right answers that had a harmless wrong side detail. A longer rubric does not make a small
   judge smarter. Its total for the small model (29/40) even equals the reviewer's 29/40, but on different answers: matching
   totals can hide poor answer-by-answer agreement. (Judge v2 ran in float32; reading long prompts in bfloat16 was about 5×
   slower on this CPU. The answers it graded are the same cached answers.)
4. **Decision:** the headline accuracy is the reviewer column; of the two automatic judges, v1 is the better one. A stronger
   judge model, or extracting the final number and comparing it exactly for the maths questions, is the next step.

## What failed and what we changed (version history of the score)

| Version | What changed | Result |
|---|---|---|
| judge v1 | the brief's prompt | small 32/40, big 35/40, router 35/40; 72/80 agreement with the review |
| judge v2 | 4 rules written from v1's real mistakes | small 29/40, big 35/40, router 32/40; 65/80 agreement (worse: kept v1 as the better judge) |
| router v1 | the brief's classifier prompt | easy→small 7/20, hard→big 16/20, 72% to big, 1.64 s routing; hold-out labels 12/20 |
| router v2 | + 8 labelled examples (few-shot, none from the test set) | easy→small 16/20, hard→big 10/20, 35% to big, 4.92 s routing; hold-out 11/20 |
| router rules | + regex for code / why / compare / arithmetic, then v1 | easy→small 7/20, hard→big 20/20, 82% to big, 1.10 s routing; hold-out 14/20 |

Other things that failed on the way:

* The first speed test gave 4 tokens/s for the 0.5B model: generating text on a CPU is limited by memory speed. bfloat16 (half the
  bytes) was 1.6× faster than float32 and 6 threads beat 10 (6 performance cores). Reading long prompts, though, was ~5× *slower*
  in bfloat16, hence float32 for the judge-only run.
* The brief's parsers were too trusting: `"INCORRECT" not in reply` scores an empty reply as CORRECT, and `"HARD" in reply` routes
  "EASY (not hard)" to the big model. Both are stricter here, with tests.
* Models now load lazily: a re-judging run never loads the small model, and loading time can never leak into a latency.

**Why the router did not win here:** every question pays an extra model call, a 0.5B model is a weak classifier, and on a CPU even a
one-word reply needs the whole prompt to be read first. The oracle shows the prize is real: 35/40 at 7.8 s per
question instead of 32/40 at 17.1 s, if routing were perfect and free.

## What I'd build next

1. A **cheap trained router**: logistic regression on sentence embeddings, trained on labelled questions; milliseconds per decision
   instead of seconds.
2. **Rule + few-shot together**, then a fresh, bigger hold-out set (40 questions is 2.5% per answer).
3. **A better judge**: a stronger model as judge, plus exact matching of the final number for maths questions.
4. **Route on cost as well as latency** with real API prices, and run the same table on Claude Haiku/Opus or Groq.
5. A **confidence fallback**: if the small model's answer looks unsure, escalate to the big model.
6. Put the router in front of a SQL agent so simple lookups use the small model.

## Project layout

```
questions.jsonl, holdout_questions.jsonl   test set (40) and hold-out set (20)
router.py                                  the brief's entry point (= llmrouter run)
src/llmrouter/                             config, data, prompts, llm/ (local, fake, anthropic, openai_compat),
                                           routing, judge, store, experiment, judge_check, report, cli, api
tests/                                     offline tests (fake model, no downloads)
results/local/                             raw cached answers, labels and verdicts (the evidence)
reports/                                   generated tables, judge checks, review labels, run logs
docs/                                      ROADMAP.md (3-day build plan), demo.gif
```

Commands: `llmrouter run | report | ask | judge-sample | judge-check | judge-agree | route-check | serve`.
Tests: `pip install -e ".[dev]"` then `pytest` (no model download needed). Licence: MIT. Model licences: Qwen2.5-0.5B-Instruct
Apache-2.0; Qwen2.5-3B-Instruct has its own Qwen research licence (check it before any commercial use).
