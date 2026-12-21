from datetime import date

import pytest

from agent.demo import demo_profile
from agent.filters import drop_reason, hard_filter
from agent.schemas import Job

TODAY = date(2026, 10, 29)
LONG = (
    "Python FastAPI PostgreSQL services for a remote-first team, with tests and code review. " * 2
)


def job(**kw):
    base = {
        "id": "1",
        "source": "s",
        "url": "u",
        "title": "Backend Engineer",
        "company": "Acme",
        "location": "Worldwide",
        "remote": True,
        "description": LONG,
        "posted_date": date(2026, 10, 27),
        "language": "en",
    }
    return Job(**{**base, **kw})


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"posted_date": date(2026, 10, 1)}, "too_old"),
        ({"description": "Short."}, "missing_description"),
        ({"description": LONG + " This role is commission only."}, "deal_breaker"),
        ({"language": "de"}, None),  # unknown codes are not filtered
        ({"remote": False, "location": "Paris, France"}, "location"),
        ({"remote": False, "location": "Algiers, Algeria"}, None),
        ({"location": "USA only"}, "location"),
        ({}, None),
    ],
)
def test_drop_reasons(overrides, reason):
    assert drop_reason(job(**overrides), demo_profile(), TODAY) == reason


def test_language_not_spoken():
    profile = demo_profile().model_copy(update={"languages": ["Arabic", "English"]})
    assert drop_reason(job(language="fr"), profile, TODAY) == "language"


def test_excluded_keywords_and_reason_counts():
    jobs = [
        job(id="1"),
        job(id="2", title="Crypto trader"),
        job(id="3", posted_date=date(2026, 9, 1)),
    ]
    kept, reasons = hard_filter(jobs, demo_profile(), TODAY, excluded_keywords=["crypto"])
    assert [j.id for j in kept] == ["1"]
    assert reasons == {"excluded_keyword": 1, "too_old": 1}
