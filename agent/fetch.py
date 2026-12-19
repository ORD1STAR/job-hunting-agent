"""Run every source in isolation: one failing source never stops the run."""

import logging
import time
from dataclasses import dataclass

from agent.normalize import normalize_job
from agent.schemas import Job, Profile
from agent.sources.base import Source

log = logging.getLogger(__name__)


class AllSourcesFailed(RuntimeError):
    pass


@dataclass
class SourceStats:
    count: int = 0
    error: str | None = None
    seconds: float = 0.0


def fetch_all(profile: Profile, sources: list[Source]) -> tuple[list[Job], dict[str, SourceStats]]:
    jobs: list[Job] = []
    stats: dict[str, SourceStats] = {}
    for source in sources:
        start = time.perf_counter()
        try:
            found = [normalize_job(job) for job in source.fetch(profile)]
            stats[source.name] = SourceStats(count=len(found))
            jobs.extend(found)
        except Exception as err:  # noqa: BLE001 - any adapter failure is isolated
            log.warning("source %s failed: %s", source.name, err)
            stats[source.name] = SourceStats(error=f"{type(err).__name__}: {err}")
        stats[source.name].seconds = round(time.perf_counter() - start, 3)
    if sources and all(s.error for s in stats.values()):
        raise AllSourcesFailed("; ".join(f"{n}: {s.error}" for n, s in stats.items()))
    return jobs, stats
