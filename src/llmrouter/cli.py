"""Command line:  llmrouter <command>   (or  python -m llmrouter <command>)

run           run strategies over questions.jsonl, judge every answer, write reports/
report        rebuild reports/ from saved results (no model calls)
ask "q"       route one question and answer it, showing the timings
judge-sample  write N judge verdicts to a file for a person to check
judge-check   agreement between the person and the judge
judge-agree   every verdict of one judge version vs a file of human labels
route-check   classifier labels on another question file (e.g. holdout_questions.jsonl)
serve         start the HTTP API (FastAPI + Uvicorn)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from llmrouter.config import Settings
from llmrouter.data import load_cases
from llmrouter.experiment import STRATEGIES, Experiment


def _settings(args) -> Settings:
    overrides = {
        k: getattr(args, k) for k in ("provider", "judge_prompt") if getattr(args, k, None)
    }
    return Settings(**overrides)


def _results_dir(s: Settings) -> Path:
    return s.results_dir / s.provider


def _experiment(s: Settings, cases, quiet: bool = False) -> Experiment:
    from llmrouter.llm import build_models

    models = build_models(s, cases)  # local models load lazily, on first use (llm/__init__.py)
    exp = Experiment(
        models,
        _results_dir(s),
        max_answer_tokens=s.max_answer_tokens,
        sleep_s=s.sleep_s,
        log=(lambda _m: None) if quiet else print,
    )
    return exp


def cmd_run(args) -> int:
    s = _settings(args)
    cases = load_cases(s.questions_path)[: args.limit or None]
    exp = _experiment(s, cases)
    for name in args.strategies:
        exp.run_strategy(name, cases, s.judge_prompt)
    print(f"real model calls this run: {exp.calls_made} (cached calls are free)")
    return cmd_report(args) if not args.limit else 0


def cmd_report(args) -> int:
    from llmrouter import report

    s = _settings(args)
    cases = load_cases(s.questions_path)
    meta = report.environment(s)
    labels, agreement = None, None
    label_file = s.reports_dir / "review_labels.jsonl"  # a person's verdicts, if you made them
    if label_file.exists():
        from llmrouter import judge_check

        rows = judge_check.read_rows(label_file)
        labels = {r["key"]: r["human"] for r in rows if r["human"] is not None}
        agreement = judge_check.compare_with_labels(_results_dir(s), rows, s.judge_prompt, s.judge)
    summary = report.build(
        _results_dir(s), cases, s.judge_prompt, STRATEGIES, meta, labels, agreement
    )
    path = report.write(s.reports_dir, summary)
    for r in summary["rows"] + ([summary["oracle"]] if summary["oracle"] else []):
        rev = r.get("reviewer_correct")
        print(
            f"{r['strategy']:21s} accuracy {r['correct']:2d}/{r['n']}  "
            f"avg latency {r['avg_latency_s']:6.2f}s  sent to big model {r['big_share']:.0%}"
            + ("" if rev is None else f"  (reviewer-graded {rev}/{r['n']})")
        )
    print(f"wrote {path}")
    return 0


def cmd_ask(args) -> int:
    from llmrouter.data import Case

    s = _settings(args)
    exp = _experiment(s, [], quiet=True)
    case = Case(id="cli", level="easy", category="", question=args.question, reference="")
    from llmrouter.prompts import ANSWER_SYSTEM
    from llmrouter.routing import classify, rule_route

    route = (rule_route(case.question) if args.router == "rules" else None) or classify(
        exp.models["small"], case.question, "v1" if args.router == "rules" else args.router
    )
    model = exp.models[route.role]
    reply = model.chat(
        [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": case.question}],
        max_tokens=s.max_answer_tokens,
    )
    how = "rule" if route.rule else f"classifier said {route.raw!r}"
    print(
        f"route : {route.label} -> {route.role} model ({model.name})  [{how}, {route.seconds:.2f}s]"
    )
    print(f"answer: {reply.text}")
    print(
        f"time  : {route.seconds + reply.seconds:.2f}s total ({route.seconds:.2f}s routing + "
        f"{reply.seconds:.2f}s answer, {reply.output_tokens} tokens)"
    )
    return 0


def cmd_judge_sample(args) -> int:
    from llmrouter import judge_check

    s = _settings(args)
    cases = load_cases(s.questions_path)
    rows = judge_check.sample(_results_dir(s), cases, s.judge_prompt, n=args.n, seed=args.seed)
    out = Path(args.out or s.reports_dir / f"judge_check_{s.judge_prompt}.jsonl")
    if out.exists() and not args.force:
        print(f"{out} exists (your labels may be in it); use --force to overwrite")
        return 1
    judge_check.write_rows(out, rows)
    print(f'wrote {len(rows)} verdicts to {out}: set "human" to true/false in each line')
    return 0


def cmd_judge_check(args) -> int:
    from llmrouter import judge_check

    result = judge_check.agreement(judge_check.read_rows(Path(args.file)))
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return 0


def cmd_judge_agree(args) -> int:
    from llmrouter import judge_check

    s = _settings(args)
    labels = judge_check.read_rows(Path(args.labels))
    result = judge_check.compare_with_labels(_results_dir(s), labels, s.judge_prompt, s.judge)
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return 0


def cmd_route_check(args) -> int:
    from llmrouter.routing import classify, rule_route

    s = _settings(args)
    cases = load_cases(args.file)
    exp = _experiment(s, cases, quiet=True)
    out = {}
    for version in args.versions:
        right = 0
        for c in cases:
            r = rule_route(c.question) if version == "rules" else None
            r = r or classify(
                exp.models["small"], c.question, "v1" if version == "rules" else version
            )
            right += (r.label == "HARD") == (c.level == "hard")
        out[version] = f"{right}/{len(cases)}"
        print(f"router {version:5s}: label matches ours on {right}/{len(cases)} questions")
    if args.save:
        Path(args.save).write_bytes((json.dumps(out, indent=1) + "\n").encode("utf-8"))
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("llmrouter.api:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="llmrouter", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    common = argparse.ArgumentParser(add_help=False)  # options every command accepts
    common.add_argument("--provider", choices=["local", "fake", "anthropic", "openai"])
    common.add_argument("--judge-prompt", choices=["v1", "v2"])
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", parents=[common], help="run strategies and write reports")
    r.add_argument(
        "--strategies",
        nargs="+",
        default=["small-only", "big-only", "router-v1"],
        choices=STRATEGIES,
    )
    r.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    r.set_defaults(func=cmd_run)

    sub.add_parser(
        "report", parents=[common], help="rebuild reports from saved results"
    ).set_defaults(func=cmd_report)

    a = sub.add_parser("ask", parents=[common], help="route and answer one question")
    a.add_argument("question")
    a.add_argument("--router", choices=["v1", "v2", "rules"], default="v1")
    a.set_defaults(func=cmd_ask)

    js = sub.add_parser("judge-sample", parents=[common], help="sample verdicts for a human check")
    js.add_argument("--n", type=int, default=10)
    js.add_argument("--seed", type=int, default=7)
    js.add_argument("--out")
    js.add_argument("--force", action="store_true")
    js.set_defaults(func=cmd_judge_sample)

    jc = sub.add_parser("judge-check", parents=[common], help="agreement between you and the judge")
    jc.add_argument("file")
    jc.set_defaults(func=cmd_judge_check)

    ja = sub.add_parser(
        "judge-agree", parents=[common], help="every verdict vs labels written by a person"
    )
    ja.add_argument("labels", nargs="?", default="reports/review_labels.jsonl")
    ja.set_defaults(func=cmd_judge_agree)

    rc = sub.add_parser(
        "route-check", parents=[common], help="classifier accuracy on another question file"
    )
    rc.add_argument("file")
    rc.add_argument("--versions", nargs="+", default=["v1", "v2", "rules"])
    rc.add_argument("--save")
    rc.set_defaults(func=cmd_route_check)

    sv = sub.add_parser("serve", parents=[common], help="start the HTTP API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
