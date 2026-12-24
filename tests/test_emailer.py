from datetime import date

from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources
from agent.emailer import render_email, safe_url, subject_for
from agent.pipeline import run_pipeline
from agent.schemas import Job, JobScore, ScoredJob, SubScores


def demo_email():
    result = run_pipeline(demo_profile(), demo_sources(), demo_llm(), today=DEMO_TODAY)
    return result, render_email(result.top, result.letters, DEMO_TODAY)


def test_subject():
    assert subject_for(date(2026, 10, 28), 5) == "Top 5 jobs for 28 Oct"


def test_one_card_per_job_with_all_fields():
    result, (subject, html) = demo_email()
    assert html.count('class="job-card"') == len(result.top) == 3
    first = result.top[0]
    assert first.job.title in html and str(first.result.score) in html
    assert "Matched:" in html and "Apply" in html and first.job.url in html
    assert html.count("<details>") == len(result.letters)
    assert subject.startswith("Top 3 jobs for")


def test_job_text_is_escaped():
    sub = SubScores(skills=1, seniority=1, location=1, interest=1, salary_company=1)
    result = JobScore(
        score=5,
        sub_scores=sub,
        matched_skills=["<b>x</b>"],
        missing_skills=[],
        red_flags=[],
        one_line_reason="<script>alert(1)</script>",
        low_confidence=False,
    )
    job = Job(
        id="1",
        source="s",
        url="javascript:alert(1)",
        title="<img src=x onerror=alert(1)>",
        company="A&B",
    )
    _, html = render_email([ScoredJob(job=job, result=result)], {}, DEMO_TODAY)
    assert "<script>" not in html and "<img" not in html
    assert "&lt;script&gt;" in html and "A&amp;B" in html
    assert 'href="#"' in html


def test_safe_url():
    assert safe_url("https://a.com/x?y=1") == "https://a.com/x?y=1"
    assert safe_url("data:text/html,hi") == "#"


def test_empty_day_message():
    _, html = render_email([], {}, DEMO_TODAY)
    assert "No job passed the threshold today." in html
