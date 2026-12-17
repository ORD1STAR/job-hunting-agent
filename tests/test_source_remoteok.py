from datetime import date
from pathlib import Path

from agent.demo import demo_profile
from agent.sources.remoteok import RemoteOKSource

FIX = Path(__file__).parent / "fixtures"


def serve(name):
    return lambda url: (FIX / name).read_text(encoding="utf-8")


def test_remoteok_skips_legal_notice_and_keeps_tags():
    jobs = RemoteOKSource(get=serve("remoteok.json")).fetch(demo_profile())
    assert [j.id for j in jobs] == ["remoteok-201", "remoteok-202"]
    first = jobs[0]
    assert first.title == "Backend Developer" and first.location == "Worldwide"
    assert "Tags: python, django, postgres" in first.description
    assert first.salary == "$50,000 - $70,000" and first.posted_date == date(2026, 10, 25)
    assert jobs[1].posted_date is not None  # parsed from epoch
