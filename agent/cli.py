"""Command line entry point: `python -m agent <command>`."""

import argparse
import json
from pathlib import Path

DEFAULT_PROFILE = Path("data") / "profile.json"


def load_profile(path: str | Path):
    from agent.profile import load_profile as load_approved

    return load_approved(path)


def load_style(path: str | Path) -> list[str]:
    """Writing samples for cover letters; missing file means no samples."""
    path = Path(path)
    if not path.exists():
        return []
    paragraphs = path.read_text(encoding="utf-8").split("\n\n")
    return [p.strip() for p in paragraphs if p.strip()]


def default_sources():
    from agent.sources.adzuna import AdzunaSource
    from agent.sources.remoteok import RemoteOKSource
    from agent.sources.remotive import RemotiveSource
    from agent.sources.rss import RssSource

    sources = [RemotiveSource(), RemoteOKSource(), RssSource(name="weworkremotely")]
    adzuna = AdzunaSource()
    return sources + [adzuna] if adzuna.enabled else sources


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
    p_run.add_argument(
        "--style",
        default=str(Path("data") / "style.txt"),
        help="your own paragraphs, blank-line separated, to guide letter tone",
    )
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

    p_prof = sub.add_parser("profile", help="build, show or approve the profile")
    p_prof.add_argument("action", choices=("build", "approve", "show"))
    p_prof.add_argument("cv", nargs="?", help="CV PDF (for build)")
    p_prof.add_argument("--profile", default=str(DEFAULT_PROFILE))

    args = parser.parse_args(argv)

    if args.command == "profile":
        from agent.profile import approve_profile, build_profile, extract_cv_text, save_profile
        from agent.profile import load_profile as load_any

        if args.action == "build":
            if not args.cv:
                parser.error("profile build needs the CV PDF path")
            from agent.llm import AnthropicLLM

            profile, _ = build_profile(llm or AnthropicLLM(), extract_cv_text(args.cv))
            save_profile(profile, args.profile)
            print(
                f"draft written to {args.profile}: review and edit it, then run "
                "`python -m agent profile approve`"
            )
        elif args.action == "approve":
            approve_profile(args.profile)
            print(f"{args.profile} approved")
        else:
            print(load_any(args.profile, require_approved=False).model_dump_json(indent=2))
        return 0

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

            profile = load_profile(args.profile)
            llm = llm or AnthropicLLM()
            sources = sources or default_sources()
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
            style_samples=load_style(args.style),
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
