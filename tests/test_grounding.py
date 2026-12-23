import json

from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources, keyword_grounding
from agent.grounding import grounded_letter
from agent.llm import FakeLLM
from agent.pipeline import run_pipeline
from agent.schemas import CoverLetter, Job
from agent.storage import Store

JOB = Job(id="j", source="s", url="u", title="Backend", company="Fintrail", description="x")
LETTER = " ".join(["solid"] * 160)


def invented():
    return CoverLetter(text=f"{LETTER} I have shipped Kafka and Rust services.", language="English")


def test_clean_letter_passes_first_try():
    outcome = grounded_letter(demo_llm(), demo_profile(), JOB)
    assert outcome.grounded and outcome.attempts == 1
    assert outcome.report.unsupported_claims == []
    assert {u.model for u in outcome.usages} == {"claude-sonnet-5-5", "claude-haiku-5-5"}


def test_unsupported_claims_trigger_regeneration_with_feedback():
    drafts = iter([invented(), CoverLetter(text=LETTER, language="English")])
    llm = FakeLLM({"CoverLetter": lambda s, u: next(drafts), "GroundingReport": keyword_grounding})
    outcome = grounded_letter(llm, demo_profile(), JOB)
    assert outcome.grounded and outcome.attempts == 2
    retry_prompt = [c for c in llm.calls if c["schema"] == "CoverLetter"][1]["user"]
    assert "claims Kafka experience" in retry_prompt


def test_letter_dropped_after_max_tries():
    llm = FakeLLM({"CoverLetter": lambda s, u: invented(), "GroundingReport": keyword_grounding})
    outcome = grounded_letter(llm, demo_profile(), JOB, max_tries=2)
    assert not outcome.grounded and outcome.letter is None
    assert outcome.check_result()["unsupported_claims"] == [
        "claims Rust experience",
        "claims Kafka experience",
    ]


def test_check_result_stored_with_letter(tmp_path):
    store = Store(tmp_path / "j.sqlite")
    run_pipeline(demo_profile(), demo_sources(), demo_llm(), store=store, today=DEMO_TODAY)
    check = json.loads(store.get_letter("remotive-1001")["check_result"])
    assert check == {"grounded": True, "attempts": 1, "unsupported_claims": []}
