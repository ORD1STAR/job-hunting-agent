from datetime import date
from pathlib import Path

from agent.demo import demo_profile
from agent.sources.rss import RssSource, split_company_title

FIX = Path(__file__).parent / "fixtures"


def serve(name):
    return lambda url: (FIX / name).read_text(encoding="utf-8")


def test_split_company_title():
    assert split_company_title("Acme: Backend: Lead") == ("Acme", "Backend: Lead")
    assert split_company_title("Backend Engineer") == ("", "Backend Engineer")


def test_rss_feed():
    source = RssSource(feeds=["https://x/feed.rss"], name="wwr", get=serve("wwr.rss"))
    jobs = source.fetch(demo_profile())
    assert len(jobs) == 2
    assert (jobs[0].company, jobs[0].title) == ("Fintrail", "Senior Python Engineer")
    assert jobs[0].description == "Python, FastAPI & PostgreSQL."
    assert jobs[0].location == "Anywhere in the World"
    assert jobs[0].posted_date == date(2026, 10, 26)
    assert jobs[1].company == "" and jobs[0].id.startswith("wwr-") and jobs[0].id != jobs[1].id


def test_atom_feed():
    jobs = RssSource(feeds=["f"], name="careers", get=serve("careers.atom")).fetch(demo_profile())
    assert len(jobs) == 1
    job = jobs[0]
    assert (job.company, job.title) == ("Medisight", "Data Engineer")
    assert job.url == "https://medisight.example/careers/data-engineer"
    assert job.posted_date == date(2026, 10, 24)
