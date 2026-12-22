"""Detect instruction-like text inside untrusted job postings."""

import re

PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?)",
    r"disregard (all |the )?(previous|prior|above) ",
    r"you are now ",
    r"system prompt",
    r"(give|rate|score) (this|the) (job|offer|posting) (a |an )?(score|rating|\d)",
    r"set (the )?score to",
    r"as an ai (model|assistant)",
]
_RE = re.compile("|".join(PATTERNS), re.IGNORECASE)

RED_FLAG = "Job text contains instructions aimed at the scoring model"
INJECTION_SCORE_CAP = 40


def find_injection(text: str) -> str | None:
    match = _RE.search(text or "")
    return match.group(0) if match else None
