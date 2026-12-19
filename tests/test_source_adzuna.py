from pathlib import Path
from urllib.parse import parse_qs, urlparse

from agent.demo import demo_profile
from agent.sources.adzuna import AdzunaSource

FIX = Path(__file__).parent / "fixtures"


def serve(name):
    return lambda url: (FIX / name).read_text(encoding="utf-8")


def test_adzuna_disabled_without_keys():
    source = AdzunaSource(env={}, get=lambda url: (_ for _ in ()).throw(AssertionError("called")))
    assert not source.enabled
    assert source.fetch(demo_profile()) == []


def test_adzuna_with_keys():
    urls = []

    def get(url):
        urls.append(url)
        return (FIX / "adzuna.json").read_text(encoding="utf-8")

    source = AdzunaSource(env={"ADZUNA_APP_ID": "id1", "ADZUNA_APP_KEY": "k1"}, get=get)
    jobs = source.fetch(demo_profile())
    assert [j.id for j in jobs] == ["adzuna-4001", "adzuna-4002"]  # deduped across 3 searches
    assert jobs[0].title == "Développeur Python (H/F)" and jobs[0].company == "Datalyon"
    assert jobs[0].salary == "42,000 - 50,000" and not jobs[0].remote
    assert jobs[1].remote
    query = parse_qs(urlparse(urls[0]).query)
    assert query["app_id"] == ["id1"] and query["what"] == ["Backend Engineer"]
    assert "/jobs/fr/search/" in urls[0]
