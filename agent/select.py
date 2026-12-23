"""Pick the jobs worth sending: the best N above a threshold, never padded."""

from datetime import date

from agent.schemas import ScoredJob

DEFAULT_TOP_N = 5
DEFAULT_MIN_SCORE = 65


def select_top(
    scored: list[ScoredJob], n: int = DEFAULT_TOP_N, min_score: int = DEFAULT_MIN_SCORE
) -> list[ScoredJob]:
    """Highest scores first; ties go to the newest posting. Fewer than n if fewer pass."""
    passing = [s for s in scored if s.result.score >= min_score]
    passing.sort(key=lambda s: (s.result.score, s.job.posted_date or date.min), reverse=True)
    return passing[:n]
