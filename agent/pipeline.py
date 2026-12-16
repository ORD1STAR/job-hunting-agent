"""Daily pipeline: fetch -> score -> top N."""

from dataclasses import dataclass, field

from agent.llm import LLM, Usage
from agent.normalize import normalize_job
from agent.schemas import Profile, ScoredJob
from agent.score import score_job
from agent.sources.base import Source


@dataclass
class RunResult:
    fetched: int = 0
    scored: list[ScoredJob] = field(default_factory=list)
    top: list[ScoredJob] = field(default_factory=list)
    usage: list[Usage] = field(default_factory=list)


def run_pipeline(profile: Profile, sources: list[Source], llm: LLM, top_n: int = 5) -> RunResult:
    result = RunResult()
    jobs = []
    for source in sources:
        jobs.extend(normalize_job(job) for job in source.fetch(profile))
    result.fetched = len(jobs)
    for job in jobs:
        score, usage = score_job(llm, profile, job)
        result.scored.append(ScoredJob(job=job, result=score))
        result.usage.append(usage)
    result.top = sorted(result.scored, key=lambda s: s.result.score, reverse=True)[:top_n]
    return result
