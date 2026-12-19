"""Daily pipeline: fetch -> dedupe -> skip already scored -> score -> top N."""

from dataclasses import dataclass, field

from agent.dedupe import dedupe
from agent.fetch import SourceStats, fetch_all
from agent.llm import LLM, SCORING_MODEL, Usage
from agent.schemas import Profile, ScoredJob
from agent.score import score_job
from agent.sources.base import Source
from agent.storage import Store


@dataclass
class RunResult:
    run_id: int | None = None
    fetched: int = 0
    duplicates: int = 0
    skipped_seen: int = 0
    scored: list[ScoredJob] = field(default_factory=list)
    top: list[ScoredJob] = field(default_factory=list)
    usage: list[Usage] = field(default_factory=list)
    source_stats: dict[str, SourceStats] = field(default_factory=dict)


def run_pipeline(
    profile: Profile,
    sources: list[Source],
    llm: LLM,
    top_n: int = 5,
    store: Store | None = None,
) -> RunResult:
    result = RunResult()
    if store is not None:
        result.run_id = store.start_run()
    jobs, result.source_stats = fetch_all(profile, sources)
    result.fetched = len(jobs)
    jobs, result.duplicates = dedupe(jobs)

    if store is not None:
        store.upsert_jobs(jobs)
        seen = store.scored_ids()
        result.skipped_seen = sum(job.id in seen for job in jobs)
        jobs = [job for job in jobs if job.id not in seen]

    for job in jobs:
        score, usage = score_job(llm, profile, job)
        result.scored.append(ScoredJob(job=job, result=score))
        result.usage.append(usage)
        if store is not None:
            store.save_score(job.id, score, run_id=result.run_id, model=SCORING_MODEL)

    result.top = sorted(result.scored, key=lambda s: s.result.score, reverse=True)[:top_n]
    if store is not None:
        store.finish_run(
            result.run_id,
            {
                "fetched": result.fetched,
                "duplicates": result.duplicates,
                "skipped_seen": result.skipped_seen,
                "scored": len(result.scored),
                "sources": {n: vars(st) for n, st in result.source_stats.items()},
            },
        )
    return result
