"""Offline demo: a sample profile, canned job feed and a rule-based fake LLM.

Lets the whole pipeline run without network access or an API key, and is the
fixture the tests build on.
"""

import json
from datetime import date
from pathlib import Path

from agent.llm import FakeLLM
from agent.schemas import CoverLetter, GroundingReport, JobScore, Profile, SubScores
from agent.sources.remotive import RemotiveSource

SAMPLES = Path(__file__).resolve().parent / "samples"
# the sample feed was saved on this day; demo runs use it as "today"
DEMO_TODAY = date(2026, 10, 29)


def demo_profile() -> Profile:
    return Profile.model_validate_json((SAMPLES / "profile.json").read_text(encoding="utf-8"))


def demo_style() -> list[str]:
    return (SAMPLES / "style.txt").read_text(encoding="utf-8").strip().split("\n\n")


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


def _between(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0]


LETTER_EN = (
    "Dear {company} team,\n\n"
    "I am applying for the {title} role. I am a {seniority}-level engineer with "
    "{years} years of experience, and my strongest skills are {skills}. {summary} "
    "Your posting describes work I already do every week: designing services, keeping "
    "them reliable and making data easy to use for the people who depend on it. "
    "I like small teams where engineers own a feature from the first discussion to "
    "production, and I write tests and documentation as part of the job, not after it. "
    "I work remotely from {location}, I am comfortable with written, asynchronous "
    "communication, and I speak {languages}. I would be glad to explain how my recent "
    "projects map to your needs and to learn more about the problems your team is "
    "solving right now. Thank you for your time and consideration.\n\n"
    "Best regards,\n{name}"
)
LETTER_FR = (
    "Bonjour à l'équipe {company},\n\n"
    "Je vous propose ma candidature pour le poste de {title}. Je suis ingénieur de "
    "niveau {seniority} avec {years} ans d'expérience, et mes compétences les plus "
    "solides sont {skills}. Votre annonce décrit un travail que je fais déjà chaque "
    "semaine : concevoir des services, les rendre fiables et rendre les données faciles "
    "à utiliser pour les équipes qui en dépendent. J'aime les petites équipes où les "
    "ingénieurs suivent une fonctionnalité de la première discussion jusqu'à la mise en "
    "production, et j'écris les tests et la documentation au fil du travail. Je travaille "
    "à distance depuis {location}, je suis à l'aise avec une communication écrite et "
    "asynchrone, et je parle {languages}. Je serais heureux de vous montrer comment mes "
    "projets récents répondent à vos besoins et d'en apprendre davantage sur les sujets "
    "de votre équipe. Merci pour votre temps et votre attention.\n\n"
    "Bien cordialement,\n{name}"
)


def template_letter(system: str, user: str) -> CoverLetter:
    """Profile-only letter in the requested language (no invented facts)."""
    language = _between(user, "<language>", "</language>")
    profile = json.loads(_between(user, "<profile>", "</profile>"))
    job = json.loads(_between(user, "<job_offer>", "</job_offer>"))
    strong = [s["name"] for s in profile["skills"] if s["level"] == "strong"][:3]
    template = LETTER_FR if language == "French" else LETTER_EN
    text = template.format(
        company=job["company"],
        title=job["title"],
        seniority=profile["seniority"],
        years=int(profile["years_experience"]),
        skills=", ".join(strong),
        summary=profile["summary"] if language != "French" else "",
        location=profile["location"],
        languages=", ".join(profile["languages"]),
        name=profile["name"],
    )
    return CoverLetter(text=text, language=language)


# tools a letter could falsely claim; the demo checker flags any not in the profile
TECH_TERMS = ["Java", "Rust", "Go", "React", "Spark", "Kafka", "Scala", "Terraform", "Kotlin"]


def keyword_grounding(system: str, user: str) -> GroundingReport:
    profile = _between(user, "<profile>", "</profile>").lower()
    letter = _between(user, "<letter>", "</letter>")
    words = set(letter.replace(",", " ").replace(".", " ").split())
    claims = [
        f"claims {t} experience" for t in TECH_TERMS if t in words and t.lower() not in profile
    ]
    return GroundingReport(unsupported_claims=claims)


def demo_llm() -> FakeLLM:
    return FakeLLM(
        responders={
            "JobScore": keyword_score,
            "CoverLetter": template_letter,
            "GroundingReport": keyword_grounding,
        }
    )
