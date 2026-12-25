"""Mask personal data (emails, phone numbers, chosen literals) before it leaves the process.

Applied to every trace export and to log records. The LLM itself still gets the
full profile; this protects what is stored or shared (traces, logs, screenshots).
"""

import logging
import re

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# digit runs with separators: +213 550 12 34 56, (06) 12-34-56-78, +33 6 12 34 56 78
PHONE_CANDIDATE_RE = re.compile(r"(?<![\w.])\+?\(?\d[\d\s().-]{6,}\d(?![\w.])")
ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
EMAIL_MASK, PHONE_MASK, TERM_MASK = "[email]", "[phone]", "[redacted]"


def _digit_count(text: str) -> int:
    return sum(c.isdigit() for c in text)


def _mask_phone(candidate: str) -> str:
    """8-15 digits is a phone number, unless it is a date or a range like '60000 - 80000'."""
    if not 8 <= _digit_count(candidate) <= 15:
        return candidate
    if ISO_DATE_RE.search(candidate) or " - " in candidate:
        return candidate
    return PHONE_MASK


class Masker:
    def __init__(self, extra_terms: list[str] | None = None):
        terms = sorted({t for t in (extra_terms or []) if t and len(t) >= 3}, key=len, reverse=True)
        self._terms = (
            re.compile("|".join(re.escape(t) for t in terms), re.IGNORECASE) if terms else None
        )

    def text(self, value: str) -> str:
        value = EMAIL_RE.sub(EMAIL_MASK, value)
        value = PHONE_CANDIDATE_RE.sub(lambda m: _mask_phone(m.group(0)), value)
        if self._terms is not None:
            value = self._terms.sub(TERM_MASK, value)
        return value

    def value(self, obj):
        """Mask strings inside nested dicts/lists; other values are returned unchanged."""
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, dict):
            return {k: self.value(v) for k, v in obj.items()}
        if isinstance(obj, list | tuple):
            return [self.value(v) for v in obj]
        return obj


class MaskingFilter(logging.Filter):
    def __init__(self, masker: Masker):
        super().__init__()
        self.masker = masker

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self.masker.text(record.getMessage())
        record.args = ()
        return True


def install_log_masking(masker: Masker, logger: logging.Logger | None = None) -> MaskingFilter:
    log_filter = MaskingFilter(masker)
    target = logger or logging.getLogger()
    target.addFilter(log_filter)
    for handler in target.handlers:
        handler.addFilter(log_filter)
    return log_filter
