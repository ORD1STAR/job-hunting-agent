"""Daily pipeline.

fetch -> dedupe -> hard filters -> skip already scored -> embedding pre-rank
-> LLM score -> top N
"""

from dataclasses import dataclass, field
from datetime import date

from agent.cost import DEFAULT_DAILY_TOKENS, TokenBudget, totals
from agent.dedupe import dedupe
from agent.embed import DEFAULT_TOP_K, Embedder, TfidfEmbedder, pre_rank
from agent.fetch import SourceStats, fetch_all
from agent.filters import hard_filter
from agent.llm import LLM, Usage
from agent.schemas import Profile, ScoredJob
from agent.score import DEFAULT_PROMPT, score_job
from agent.select import DEFAULT_MIN_SCORE, DEFAULT_TOP_N, select_top
from agent.sources.base import Source
from agent.storage import Store


@dataclass
class RunResult:
    run_id: int | None = None
    fetched: int = 0
    duplicates: int = 0
    filtered: dict[str, int] = field(default_factory=dict)
    skipped_seen: int = 0
    pre_ranked: int = 0
    scored: list[ScoredJob] = field(default_factory=list)
    top: list[ScoredJob] = field(default_factory=list)
    usage: list[Usage] = field(default_factory=list)
    source_stats: dict[str, SourceStats] = field(default_factory=dict)
    budget_stopped: bool = False

    @property
    def totals(self) -> dict:
        return totals(self.usage)


def run_pipeline(
    profile: Profile,
    sources: list[Source],
    llm: LLM,
    top_n: int = DEFAULT_TOP_N,
    store: Store | None = None,
    today: date | None = None,
    excluded_keywords: list[str] | None = None,
    top_k: int = DEFAULT_TOP_K,
    embedder: Embedder | None = None,
    prompt_version: str = DEFAULT_PROMPT,
    daily_token_limit: int = DEFAULT_DAILY_TOKENS,
    min_score: int = DEFAULT_MIN_SCORE,
) -> RunResult:
    result = RunResult()
    if store is not None:
        result.run_id = store.start_run()
    jobs, result.source_stats = fetch_all(profile, sources)
    result.fetched = len(jobs)
    jobs, result.duplicates = dedupe(jobs)
    jobs, result.filtered = hard_filter(jobs, profile, today, excluded_keywords)

    if store is not None:
        store.upsert_jobs(jobs)
        seen = store.scored_ids()
        result.skipped_seen = sum(job.id in seen for job in jobs)
        jobs = [job for job in jobs if job.id not in seen]

    ranked = pre_rank(profile, jobs, embedder or TfidfEmbedder(), k=top_k)
    jobs = [job for job, _ in ranked]
    result.pre_ranked = len(jobs)

    spent_today = store.tokens_spent_today() if store is not None else 0
    budget = TokenBudget(daily_limit=daily_token_limit, spent=spent_today)
    for job in jobs:
        if not budget.can_afford():
            result.budget_stopped = True
            break
        outcome = score_job(llm, profile, job, prompt_version)
        budget.record(outcome.usage)
        result.scored.append(ScoredJob(job=job, result=outcome.score))
        result.usage.append(outcome.usage)
        if store is not None:
            store.save_score(
                job.id,
                outcome.score,
                run_id=result.run_id,
                model=outcome.model,
                prompt_version=outcome.prompt_version,
            )

    result.top = select_top(result.scored, n=top_n, min_score=min_score)
    if store is not None:
        store.finish_run(
            result.run_id,
            {
                "fetched": result.fetched,
                "duplicates": result.duplicates,
                "filtered": result.filtered,
                "skipped_seen": result.skipped_seen,
                "pre_ranked": result.pre_ranked,
                "budget_stopped": result.budget_stopped,
                **result.totals,
                "scored": len(result.scored),
                "sources": {n: vars(st) for n, st in result.source_stats.items()},
            },
        )
    return result
