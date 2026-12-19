"""Remove duplicate offers within and across sources."""

import re
import urllib.parse
from difflib import SequenceMatcher

from agent.schemas import Job

SIMILARITY = 0.88
_COMPANY_SUFFIX_RE = re.compile(r"\b(inc|ltd|llc|sas|sarl|gmbh|corp|co|spa)\b\.?")
_NON_WORD_RE = re.compile(r"[^\w\s]")


def _norm(text: str) -> str:
    text = _NON_WORD_RE.sub(" ", text.lower())
    return " ".join(_COMPANY_SUFFIX_RE.sub(" ", text).split())


def _url_key(url: str) -> str:
    parts = urllib.parse.urlsplit(url.strip().lower())
    return f"{parts.netloc.removeprefix('www.')}{parts.path.rstrip('/')}"


def _similar(a: Job, b: Job) -> bool:
    if _norm(a.company) != _norm(b.company) or not _norm(a.company):
        return False
    title = SequenceMatcher(None, _norm(a.title), _norm(b.title)).ratio()
    location = SequenceMatcher(None, _norm(a.location), _norm(b.location)).ratio()
    return title >= SIMILARITY and (location >= 0.6 or not a.location or not b.location)


def dedupe(jobs: list[Job]) -> tuple[list[Job], int]:
    """Drop URL duplicates and near duplicates; keep the copy with the longest description."""
    kept: list[Job] = []
    by_url: dict[str, int] = {}
    for job in jobs:
        key = _url_key(job.url)
        match = by_url.get(key)
        if match is None:
            match = next((i for i, other in enumerate(kept) if _similar(job, other)), None)
        if match is None:
            by_url[key] = len(kept)
            kept.append(job)
        elif len(job.description) > len(kept[match].description):
            kept[match] = job
            by_url[key] = match
    return kept, len(jobs) - len(kept)
