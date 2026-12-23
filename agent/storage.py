"""SQLite storage for jobs, scores, runs and sent emails."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from agent.schemas import Job, JobScore

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    company TEXT NOT NULL,
    data TEXT NOT NULL,
    first_seen TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    stats TEXT
);
CREATE TABLE IF NOT EXISTS scores (
    job_id TEXT PRIMARY KEY REFERENCES jobs(id),
    run_id INTEGER REFERENCES runs(id),
    score INTEGER NOT NULL,
    result TEXT NOT NULL,
    model TEXT,
    prompt_version TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS letters (
    job_id TEXT PRIMARY KEY REFERENCES jobs(id),
    run_id INTEGER REFERENCES runs(id),
    language TEXT,
    text TEXT NOT NULL,
    check_result TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS emails (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER REFERENCES runs(id),
    recipient TEXT,
    subject TEXT NOT NULL,
    html TEXT NOT NULL,
    sent_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Store:
    def __init__(self, path: str | Path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # --- runs ---------------------------------------------------------------
    def start_run(self) -> int:
        cur = self.conn.execute("INSERT INTO runs (started_at) VALUES (?)", (_now(),))
        self.conn.commit()
        return cur.lastrowid

    def finish_run(self, run_id: int, stats: dict) -> None:
        self.conn.execute(
            "UPDATE runs SET finished_at = ?, stats = ? WHERE id = ?",
            (_now(), json.dumps(stats), run_id),
        )
        self.conn.commit()

    def tokens_spent_today(self) -> int:
        """Tokens used by runs started today (UTC), for the daily budget."""
        today = _now()[:10]
        total = 0
        for row in self.conn.execute(
            "SELECT stats FROM runs WHERE started_at LIKE ?", (f"{today}%",)
        ):
            stats = json.loads(row["stats"]) if row["stats"] else {}
            total += stats.get("input_tokens", 0) + stats.get("output_tokens", 0)
        return total

    def run_stats(self, run_id: int) -> dict:
        row = self.conn.execute("SELECT stats FROM runs WHERE id = ?", (run_id,)).fetchone()
        return json.loads(row["stats"]) if row and row["stats"] else {}

    # --- jobs and scores ----------------------------------------------------
    def upsert_jobs(self, jobs: list[Job]) -> int:
        """Insert unseen jobs; returns how many were new."""
        before = self.count("jobs")
        self.conn.executemany(
            "INSERT OR IGNORE INTO jobs (id, source, url, title, company, data, first_seen) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (j.id, j.source, j.url, j.title, j.company, j.model_dump_json(), _now())
                for j in jobs
            ],
        )
        self.conn.commit()
        return self.count("jobs") - before

    def scored_ids(self) -> set[str]:
        return {row["job_id"] for row in self.conn.execute("SELECT job_id FROM scores")}

    def save_score(
        self,
        job_id: str,
        result: JobScore,
        run_id: int | None = None,
        model: str | None = None,
        prompt_version: str | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO scores "
            "(job_id, run_id, score, result, model, prompt_version, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (job_id, run_id, result.score, result.model_dump_json(), model, prompt_version, _now()),
        )
        self.conn.commit()

    def get_score(self, job_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM scores WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    # --- letters ------------------------------------------------------------
    def save_letter(
        self,
        job_id: str,
        text: str,
        language: str,
        run_id: int | None = None,
        check_result: dict | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO letters (job_id, run_id, language, text, check_result, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                job_id,
                run_id,
                language,
                text,
                json.dumps(check_result) if check_result else None,
                _now(),
            ),
        )
        self.conn.commit()

    def get_letter(self, job_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM letters WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    # --- emails -------------------------------------------------------------
    def save_email(self, run_id: int | None, recipient: str | None, subject: str, html: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO emails (run_id, recipient, subject, html, sent_at) VALUES (?, ?, ?, ?, ?)",
            (run_id, recipient, subject, html, _now()),
        )
        self.conn.commit()
        return cur.lastrowid

    def count(self, table: str) -> int:
        if table not in {"jobs", "runs", "scores", "letters", "emails"}:
            raise ValueError(table)
        return self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
