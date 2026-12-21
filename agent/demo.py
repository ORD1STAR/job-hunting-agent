"""Offline demo: a sample profile, canned job feed and a rule-based fake LLM.

Lets the whole pipeline run without network access or an API key, and is the
fixture the tests build on.
"""

import json
from datetime import date
from pathlib import Path

from agent.llm import FakeLLM
from agent.schemas import JobScore, Profile, SubScores
from agent.sources.remotive import RemotiveSource

SAMPLES = Path(__file__).resolve().parent / "samples"
# the sample feed was saved on this day; demo runs use it as "today"
DEMO_TODAY = date(2026, 10, 29)


def demo_profile() -> Profile:
    return Profile.model_validate_json((SAMPLES / "profile.json").read_text(encoding="utf-8"))


def sample_get(url: str) -> str:
    """Serves the saved Remotive response for any Remotive URL."""
    if "remotive.com" in url:
        return (SAMPLES / "remotive.json").read_text(encoding="utf-8")
    raise ValueError(f"no sample for {url}")


def demo_sources():
    return [RemotiveSource(get=sample_get)]


def keyword_score(system: str, user: str) -> JobScore:
    """Deterministic scorer: skill overlap between profile and job text."""
    profile_part = user.split("<job_offer>")[0]
    job_part = user.split("<job_offer>")[1].lower()
    profile = json.loads(profile_part.split("<profile>")[1].split("</profile>")[0])
    skills = [s["name"] for s in profile["skills"]]
    matched = [s for s in skills if s.lower() in job_part]
    missing = [s for s in skills if s not in matched][:3]
    skill_pts = round(40 * len(matched) / len(skills))
    title_hit = any(t.lower() in job_part for t in profile["target_titles"])
    sub = SubScores(
        skills=skill_pts,
        seniority=14 if "senior" not in job_part else 8,
        location=15 if '"remote": true' in job_part else 6,
        interest=13 if title_hit else 5,
        salary_company=6,
    )
    total = sum(sub.model_dump().values())
    return JobScore(
        score=total,
        sub_scores=sub,
        matched_skills=matched,
        missing_skills=missing,
        red_flags=[],
        one_line_reason=f"Matches {len(matched)} of your skills"
        + (" and a target title" if title_hit else ""),
        low_confidence=len(job_part) < 300,
    )


def demo_llm() -> FakeLLM:
    return FakeLLM(responders={"JobScore": keyword_score})
