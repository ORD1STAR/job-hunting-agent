from agent.dedupe import dedupe
from agent.schemas import Job


def job(i, url, title="Backend Engineer", company="Acme", location="Remote", desc="x"):
    return Job(
        id=str(i),
        source="s",
        url=url,
        title=title,
        company=company,
        location=location,
        description=desc,
    )


def test_url_duplicates_removed():
    jobs = [job(1, "https://www.a.com/jobs/1/"), job(2, "https://a.com/jobs/1?utm=x")]
    kept, removed = dedupe(jobs)
    assert removed == 1 and len(kept) == 1


def test_near_duplicates_across_sources_keep_longest_description():
    jobs = [
        job(1, "https://remotive.com/1", "Backend Engineer (Python)", "Acme Inc.", desc="short"),
        job(
            2,
            "https://remoteok.com/9",
            "Backend Engineer - Python",
            "ACME",
            desc="much longer text",
        ),
        job(3, "https://x.com/3", "Frontend Engineer", "Acme"),
    ]
    kept, removed = dedupe(jobs)
    assert removed == 1
    assert [j.id for j in kept] == ["2", "3"]


def test_same_title_different_company_is_kept():
    kept, removed = dedupe(
        [job(1, "https://a/1", company="Acme"), job(2, "https://b/2", company="Beta")]
    )
    assert removed == 0 and len(kept) == 2


def test_same_company_different_city_is_kept():
    jobs = [job(1, "https://a/1", location="Paris"), job(2, "https://a/2", location="Montréal")]
    assert dedupe(jobs)[1] == 0


def test_pipeline_dedupes_across_sources():
    from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources
    from agent.pipeline import run_pipeline

    result = run_pipeline(demo_profile(), demo_sources() * 2, demo_llm(), today=DEMO_TODAY)
    assert result.fetched == 16 and result.duplicates == 8
    assert len(result.scored) == 4
