"""Text clean-up, language detection and date parsing for job postings."""

import html
import re
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime

from agent.schemas import Job

_TAG_RE = re.compile(r"<[^>]+>")
_SPACES_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-zàâçéèêëîïôûùüÿœ']+")

# short, frequent function words are enough to tell English from French
_STOPWORDS = {
    "en": {"the", "and", "with", "you", "for", "our", "will", "are", "of", "to", "in", "we", "is"},
    "fr": {
        "le",
        "la",
        "les",
        "et",
        "avec",
        "vous",
        "pour",
        "nous",
        "des",
        "une",
        "est",
        "du",
        "de",
    },
}
_RELATIVE_RE = re.compile(r"(\d+)\s*(minute|hour|day|week|month)s?\s+ago", re.IGNORECASE)
_RELATIVE_DAYS = {"minute": 0, "hour": 0, "day": 1, "week": 7, "month": 30}


def clean_text(text: str | None) -> str:
    """Strip HTML tags and entities, collapse whitespace."""
    text = _TAG_RE.sub(" ", text or "")
    return _SPACES_RE.sub(" ", html.unescape(text)).strip()


def detect_language(text: str) -> str:
    """'en', 'fr' or 'other', from stopword counts."""
    words = _WORD_RE.findall(text.lower())
    if len(words) < 5:
        return "other"
    counts = {lang: sum(w in stops for w in words) for lang, stops in _STOPWORDS.items()}
    best = max(counts, key=counts.get)
    return best if counts[best] >= 2 else "other"


def parse_date(value, today: date | None = None) -> date | None:
    """Date from ISO 8601, RFC 2822 (RSS) or 'N days ago'; None when unreadable."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, int | float):
        return datetime.fromtimestamp(value).date()
    text = str(value).strip()
    today = today or date.today()
    if text.lower() in ("today", "just now"):
        return today
    if text.lower() == "yesterday":
        return today - timedelta(days=1)
    match = _RELATIVE_RE.search(text)
    if match:
        return today - timedelta(days=int(match.group(1)) * _RELATIVE_DAYS[match.group(2).lower()])
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        pass
    try:
        return parsedate_to_datetime(text).date()
    except (TypeError, ValueError):
        return None


def normalize_job(job: Job) -> Job:
    """Clean title/company/description and fill the language when missing."""
    description = clean_text(job.description)
    return job.model_copy(
        update={
            "title": clean_text(job.title),
            "company": clean_text(job.company),
            "location": clean_text(job.location),
            "description": description,
            "language": job.language or detect_language(f"{job.title} {description}"),
        }
    )
