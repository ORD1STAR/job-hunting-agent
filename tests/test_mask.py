import json
import logging

import pytest

from agent.mask import Masker, install_log_masking
from agent.tracing import JsonlBackend, Trace


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mail me: sample.candidate+cv@gmail.com", "mail me: [email]"),
        ("call +213 550 12 34 56 today", "call [phone] today"),
        ("tel (06) 12-34-56-78", "tel [phone]"),
        ("0550123456", "[phone]"),
    ],
)
def test_masks_emails_and_phones(text, expected):
    assert Masker().text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "4 years of Python",
        "salary 60000 - 80000",
        "posted 2026-10-27",
        "version 3.12.1",
        "score 75",
    ],
)
def test_keeps_normal_numbers(text):
    assert Masker().text(text) == text


def test_extra_terms_and_nested_values():
    masker = Masker(extra_terms=["Rue Didouche Mourad 12"])
    data = {"input": "lives at rue didouche mourad 12", "list": ["a@b.co"], "n": 3}
    assert masker.value(data) == {"input": "lives at [redacted]", "list": ["[email]"], "n": 3}


def test_trace_export_is_masked(tmp_path):
    trace = Trace("run", backend=JsonlBackend(tmp_path), masker=Masker())
    with trace.span("score.job", note="contact me at someone@example.com or +33 6 12 34 56 78"):
        pass
    trace.flush()
    raw = next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8")
    assert "someone@example.com" not in raw and "12 34 56 78" not in raw
    assert json.loads(raw)["spans"][0]["note"] == "contact me at [email] or [phone]"


def test_log_records_are_masked(caplog):
    logger = logging.getLogger("agent.test_mask")
    install_log_masking(Masker(), logger)
    with caplog.at_level(logging.INFO, logger="agent.test_mask"):
        logger.info("sending to %s", "me@example.com")
    assert "me@example.com" not in caplog.text and "[email]" in caplog.text
