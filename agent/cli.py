"""Command line entry point: `python -m agent <command>`."""

import argparse
import json
from pathlib import Path

DEFAULT_PROFILE = Path("data") / "profile.json"


def load_profile(path: str | Path):
    from agent.schemas import Profile

    return Profile.model_validate_json(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None, llm=None, sources=None) -> int:
    parser = argparse.ArgumentParser(prog="agent")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="fetch, score and print the top jobs")
    p_run.add_argument("--profile", default=str(DEFAULT_PROFILE))
    p_run.add_argument("--top", type=int, default=5)
    p_run.add_argument("--min-score", type=int, default=65)
    p_run.add_argument("--preview", help="write the HTML email to this file")
    p_run.add_argument("--send", action="store_true", help="send the email over SMTP")
    p_run.add_argument("--out", default="out", help="dry-run output folder")
    p_run.add_argument("--traces", default="traces", help="JSONL trace folder (no Langfuse keys)")
    p_run.add_argument("--demo", action="store_true", help="offline demo data and fake LLM")
    p_run.add_argument("--db", help="SQLite file (default: data/jobs.sqlite, none in --demo)")

    p_eval = sub.add_parser("eval", help="compare scorer variants against your labels")
    p_eval.add_argument("--labeled", default="eval/labeled_jobs.json")
    p_eval.add_argument("--profile", default=str(DEFAULT_PROFILE))
    p_eval.add_argument(
        "--variants",
        nargs="+",
        default=["score_v1", "score_v2"],
        help="prompt versions; add @model to change the model",
    )
    p_eval.add_argument("--repeats", type=int, default=3)
    p_eval.add_argument("--out", default="eval/report.md")
    p_eval.add_argument("--demo", action="store_true", help="sample labels and fake LLM")

    args = parser.parse_args(argv)

    if args.command == "eval":
        from agent.evaluate import Variant, compare, load_labeled, report_markdown

        if args.demo:
            from agent.demo import SAMPLES, demo_llm, demo_profile

            profile, llm = demo_profile(), llm or demo_llm()
            labeled = load_labeled(SAMPLES / "labeled_jobs.json")
        else:
            from agent.llm import AnthropicLLM

            profile, llm = load_profile(args.profile), llm or AnthropicLLM()
            labeled = load_labeled(args.labeled)
        variants = []
        for spec in args.variants:
            prompt, _, model = spec.partition("@")
            variants.append(Variant(spec, prompt, model) if model else Variant(spec, prompt))
        report = report_markdown(compare(llm, profile, labeled, variants, args.repeats))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(report)
        return 0

    if args.command == "run":
        from agent.pipeline import run_pipeline

        if args.demo:
            from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources

            profile, llm, sources = demo_profile(), llm or demo_llm(), sources or demo_sources()
            today, embedder = DEMO_TODAY, None
        else:
            from agent.llm import AnthropicLLM
            from agent.sources.remotive import RemotiveSource

            profile = load_profile(args.profile)
            llm = llm or AnthropicLLM()
            sources = sources or [RemotiveSource()]
            from agent.embed import get_embedder

            today, embedder = None, get_embedder()
        from agent.storage import Store

        db = args.db or (None if args.demo else str(Path("data") / "jobs.sqlite"))
        store = Store(db) if db else None
        from agent.mask import Masker, install_log_masking
        from agent.tracing import Trace, default_backend

        masker = Masker(extra_terms=[profile.name])
        install_log_masking(masker)
        trace = Trace("daily_run", backend=default_backend(trace_dir=args.traces), masker=masker)
        result = run_pipeline(
            profile,
            sources,
            llm,
            top_n=args.top,
            store=store,
            today=today,
            embedder=embedder,
            min_score=args.min_score,
            trace=trace,
        )
        print(f"fetched {result.fetched} jobs, scored {len(result.scored)}")
        for rank, item in enumerate(result.top, start=1):
            r = item.result
            print(f"{rank}. [{r.score}] {item.job.title} - {item.job.company}: {r.one_line_reason}")
        from datetime import date

        from agent.emailer import render_email
        from agent.send import deliver

        subject, html = render_email(result.top, result.letters, today or date.today())
        if args.preview:
            Path(args.preview).parent.mkdir(parents=True, exist_ok=True)
            Path(args.preview).write_text(html, encoding="utf-8")
            print(f"email preview written to {args.preview}")
        with trace.span("email_send", dry_run=not args.send, jobs=len(result.top)):
            where = deliver(
                subject,
                html,
                dry_run=not args.send,
                out_dir=args.out,
                store=store,
                run_id=result.run_id,
            )
        trace.flush()
        print(f"email {'sent to' if args.send else 'written to'} {where}")
        if result.budget_stopped:
            print("stopped early: daily token limit reached")
        print(json.dumps(result.totals))
    return 0
