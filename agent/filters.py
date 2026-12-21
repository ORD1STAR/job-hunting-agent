"""Hard filters applied before any LLM token is spent. Every drop has a reason."""

from collections import Counter
from datetime import date, timedelta

from agent.schemas import Job, Profile

MAX_AGE_DAYS = 14
MIN_DESCRIPTION = 80
LANGUAGE_NAMES = {"en": "english", "fr": "french"}


def _country_terms(profile: Profile) -> set[str]:
    """Words of the profile location ('Algiers, Algeria' -> {'algiers', 'algeria'})."""
    return {part.strip().lower() for part in profile.location.split(",") if part.strip()}


def drop_reason(
    job: Job, profile: Profile, today: date, excluded_keywords: list[str] | None = None
) -> str | None:
    if job.posted_date and job.posted_date < today - timedelta(days=MAX_AGE_DAYS):
        return "too_old"
    if len(job.description) < MIN_DESCRIPTION:
        return "missing_description"

    text = f"{job.title} {job.description}".lower()
    if any(k.lower() in text for k in profile.deal_breakers):
        return "deal_breaker"
    if any(k.lower() in text for k in excluded_keywords or []):
        return "excluded_keyword"

    spoken = {lang.lower() for lang in profile.languages}
    lang_name = LANGUAGE_NAMES.get(job.language or "")
    if lang_name and lang_name not in spoken:
        return "language"

    location = job.location.lower()
    home = _country_terms(profile)
    if profile.remote_preference == "remote" and not job.remote:
        if not any(term in location for term in home):
            return "location"
    if "only" in location and not any(term in location for term in home):
        return "location"  # e.g. "USA only" remote roles
    return None


def hard_filter(
    jobs: list[Job],
    profile: Profile,
    today: date | None = None,
    excluded_keywords: list[str] | None = None,
) -> tuple[list[Job], dict[str, int]]:
    today = today or date.today()
    kept, reasons = [], Counter()
    for job in jobs:
        reason = drop_reason(job, profile, today, excluded_keywords)
        if reason:
            reasons[reason] += 1
        else:
            kept.append(job)
    return kept, dict(reasons)
