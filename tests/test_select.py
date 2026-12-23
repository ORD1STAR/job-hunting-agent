from datetime import date

from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources
from agent.pipeline import run_pipeline
from agent.schemas import Job, JobScore, ScoredJob, SubScores
from agent.select import select_top


def scored(i, score, posted=None):
    sub = SubScores(skills=0, seniority=0, location=0, interest=0, salary_company=0)
    result = JobScore(
        score=score,
        sub_scores=sub,
        matched_skills=[],
        missing_skills=[],
        red_flags=[],
        one_line_reason="",
        low_confidence=False,
    )
    job = Job(id=str(i), source="s", url="u", title="t", company="c", posted_date=posted)
    return ScoredJob(job=job, result=result)


def test_threshold_and_never_pad():
    top = select_top([scored(1, 90), scored(2, 64), scored(3, 70)], n=5, min_score=65)
    assert [s.job.id for s in top] == ["1", "3"]


def test_keeps_at_most_n():
    top = select_top([scored(i, 80 + i) for i in range(8)], n=5)
    assert [s.result.score for s in top] == [87, 86, 85, 84, 83]


def test_ties_broken_by_newest_date():
    items = [scored(1, 80, date(2026, 10, 1)), scored(2, 80, date(2026, 10, 20)), scored(3, 80)]
    assert [s.job.id for s in select_top(items)] == ["2", "1", "3"]


def test_pipeline_applies_threshold():
    result = run_pipeline(
        demo_profile(), demo_sources(), demo_llm(), today=DEMO_TODAY, min_score=68
    )
    assert all(s.result.score >= 68 for s in result.top)
    assert len(result.top) < len(result.scored)
