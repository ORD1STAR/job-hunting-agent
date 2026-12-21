from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources
from agent.pipeline import run_pipeline
from agent.storage import Store


def test_tables_created_on_first_use(tmp_path):
    store = Store(tmp_path / "db" / "jobs.sqlite")
    names = {r[0] for r in store.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"jobs", "scores", "runs", "emails"} <= names


def test_second_run_skips_already_scored_jobs(tmp_path):
    store = Store(tmp_path / "jobs.sqlite")
    first = run_pipeline(demo_profile(), demo_sources(), demo_llm(), store=store, today=DEMO_TODAY)
    assert len(first.scored) == 4
    llm = demo_llm()
    second = run_pipeline(demo_profile(), demo_sources(), llm, store=store, today=DEMO_TODAY)
    assert second.skipped_seen == 4 and second.scored == []
    assert llm.calls == []  # no tokens spent on known jobs


def test_rerun_does_not_duplicate_rows(tmp_path):
    store = Store(tmp_path / "jobs.sqlite")
    for _ in range(2):
        run_pipeline(demo_profile(), demo_sources(), demo_llm(), store=store, today=DEMO_TODAY)
    assert store.count("jobs") == 4  # only jobs that pass the filters
    assert store.count("scores") == 4
    assert store.count("runs") == 2


def test_run_stats_and_score_rows(tmp_path):
    store = Store(tmp_path / "jobs.sqlite")
    result = run_pipeline(demo_profile(), demo_sources(), demo_llm(), store=store, today=DEMO_TODAY)
    stats = store.run_stats(result.run_id)
    assert (stats["fetched"], stats["skipped_seen"], stats["scored"]) == (8, 0, 4)
    assert stats["sources"]["remotive"]["count"] == 8
    row = store.get_score("remotive-1001")
    assert row["model"] == "claude-sonnet-5-5" and row["score"] > 0


def test_save_email(tmp_path):
    store = Store(":memory:")
    store.save_email(None, "me@example.com", "Top jobs", "<html></html>")
    assert store.count("emails") == 1


def test_cli_uses_db(tmp_path, capsys):
    from agent.cli import main

    db = tmp_path / "j.sqlite"
    assert main(["run", "--demo", "--db", str(db)]) == 0
    assert Store(db).count("scores") == 4
