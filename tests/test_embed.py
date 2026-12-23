import numpy as np

from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources
from agent.embed import TfidfEmbedder, get_embedder, pre_rank
from agent.pipeline import run_pipeline
from agent.schemas import Job


def job(i, title, desc):
    return Job(id=str(i), source="s", url=f"u{i}", title=title, company="c", description=desc)


JOBS = [
    job(1, "Chef de cuisine", "Restaurant kitchen, menus, food cost"),
    job(2, "Backend Engineer", "Python FastAPI PostgreSQL APIs Docker AWS data pipelines"),
    job(3, "Accountant", "Ledgers, IFRS, month end closing"),
    job(4, "Data Engineer", "Airflow Pandas Python PostgreSQL pipelines"),
]


def test_pre_rank_keeps_most_similar_first():
    ranked = pre_rank(demo_profile(), JOBS, TfidfEmbedder(), k=2)
    assert {j.id for j, _ in ranked} == {"2", "4"}
    assert ranked[0][1] >= ranked[1][1] > 0


def test_only_top_k_reach_the_scorer():
    llm = demo_llm()
    result = run_pipeline(
        demo_profile(),
        demo_sources(),
        llm,
        today=DEMO_TODAY,
        top_k=2,
        embedder=TfidfEmbedder(),
        write_letters=False,
    )
    assert len(llm.calls) == 2 and len(result.scored) == 2
    assert result.pre_ranked == 2


def test_fallback_to_tfidf_when_model_cannot_load():
    def failing_loader(name):
        raise OSError("no network")

    embedder = get_embedder(loader=failing_loader)
    assert embedder.name == "tfidf"


def test_custom_embedder_is_used():
    class Fixed:
        name = "fixed"

        def similarities(self, query, docs):
            return np.arange(len(docs), dtype=float)

    ranked = pre_rank(demo_profile(), JOBS, Fixed(), k=1)
    assert ranked[0][0].id == "4"


def test_empty_job_list():
    assert pre_rank(demo_profile(), [], TfidfEmbedder()) == []
