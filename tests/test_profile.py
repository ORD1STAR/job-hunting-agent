from pathlib import Path

import pytest
import yaml

from agent.cli import main
from agent.demo import demo_profile
from agent.llm import FakeLLM
from agent.profile import (
    ProfileNotApproved,
    approve_profile,
    build_profile,
    extract_cv_text,
    load_profile,
    save_profile,
)

ROOT = Path(__file__).resolve().parent.parent


def make_pdf(path, lines):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page = doc.new_page()
    for i, line in enumerate(lines):
        page.insert_text((72, 72 + 18 * i), line)
    doc.save(str(path))


def model_says_approved(system, user):
    assert "<cv>" in user and "Python" in user
    return demo_profile()  # sample profile has approved=True


def test_extract_text_from_pdf(tmp_path):
    pdf = tmp_path / "cv.pdf"
    make_pdf(pdf, ["Sample Candidate", "Backend engineer - Python, FastAPI, PostgreSQL"])
    text = extract_cv_text(pdf)
    assert "Sample Candidate" in text and "FastAPI" in text


def test_build_always_returns_a_draft(tmp_path):
    profile, usage = build_profile(FakeLLM({"Profile": model_says_approved}), "Python dev CV")
    assert profile.approved is False
    assert usage.model == "claude-haiku-5-5"


def test_run_refuses_unapproved_profile(tmp_path):
    path = save_profile(demo_profile().model_copy(update={"approved": False}), tmp_path / "p.json")
    with pytest.raises(ProfileNotApproved):
        load_profile(path)
    assert approve_profile(path).approved
    assert load_profile(path).name == "Sample Candidate"


def test_cli_build_approve_flow(tmp_path, capsys):
    pdf, path = tmp_path / "cv.pdf", tmp_path / "data" / "profile.json"
    make_pdf(pdf, ["Sample Candidate", "Python developer, 4 years"])
    llm = FakeLLM({"Profile": model_says_approved})
    assert main(["profile", "build", str(pdf), "--profile", str(path)], llm=llm) == 0
    assert "review and edit" in capsys.readouterr().out
    with pytest.raises(ProfileNotApproved):
        main(["run", "--profile", str(path), "--db", str(tmp_path / "j.sqlite")], llm=llm)
    assert main(["profile", "approve", "--profile", str(path)]) == 0
    assert load_profile(path).approved


def test_daily_workflow_is_scheduled_and_gated():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "daily.yml").read_text(encoding="utf-8"))
    triggers = wf[True] if True in wf else wf["on"]  # YAML 1.1 reads `on` as True
    assert triggers["schedule"][0]["cron"] == "30 6 * * *"
    job = wf["jobs"]["run"]
    assert "JOB_AGENT_ENABLED" in job["if"]
    run_step = job["steps"][-1]
    assert "--send" in run_step["run"]
    assert run_step["env"]["ANTHROPIC_API_KEY"] == "${{ secrets.ANTHROPIC_API_KEY }}"
