import pytest

from agent.cli import main
from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources, sample_get
from agent.llm import AnthropicLLM, FakeLLM, LLMError
from agent.pipeline import run_pipeline
from agent.prompts import load_prompt
from agent.schemas import JobScore, SubScores
from agent.score import build_prompt, score_job
from agent.sources.remotive import RemotiveSource


def test_profile_sample_is_valid():
    profile = demo_profile()
    assert "Python" in profile.skill_names()
    assert profile.remote_preference == "remote"


def test_remotive_adapter_parses_and_dedupes():
    jobs = RemotiveSource(get=sample_get).fetch(demo_profile())
    assert len(jobs) == 8  # same feed returned for 3 titles, deduped by id
    first = jobs[0]
    assert first.id == "remotive-1001" and first.remote and first.posted_date.year == 2026
    assert "<p>" not in first.description


def test_prompt_separates_untrusted_job_text():
    job = RemotiveSource(get=sample_get).fetch(demo_profile())[4]
    prompt = build_prompt(demo_profile(), job)
    assert prompt.index("<profile>") < prompt.index("<job_offer>")
    assert "untrusted data" in load_prompt("score_v1").text


def test_score_total_is_forced_to_sum_of_sub_scores():
    sub = SubScores(skills=30, seniority=10, location=10, interest=10, salary_company=5)

    def bad_total(system, user):
        return JobScore(score=99, sub_scores=sub, matched_skills=[], missing_skills=[],
                        red_flags=[], one_line_reason="x", low_confidence=False)  # fmt: skip

    job = RemotiveSource(get=sample_get).fetch(demo_profile())[0]
    outcome = score_job(FakeLLM({"JobScore": bad_total}), demo_profile(), job)
    assert outcome.score.score == 65
    assert outcome.usage.model == "claude-sonnet-5-5"


def test_pipeline_ranks_relevant_jobs_first():
    result = run_pipeline(demo_profile(), demo_sources(), demo_llm(), top_n=3, today=DEMO_TODAY)
    assert result.fetched == 8 and len(result.scored) == 4
    assert result.filtered == {"missing_description": 4}
    titles = [s.job.title for s in result.top]
    assert titles[0] == "Backend Engineer (Python)"
    assert "Sales Associate" not in titles
    scores = [s.result.score for s in result.top]
    assert scores == sorted(scores, reverse=True)


def test_fake_llm_without_responder_raises():
    with pytest.raises(LLMError):
        FakeLLM().structured(model="m", system="s", user="u", schema=JobScore)


class _Resp:
    def __init__(self, parsed, stop_reason="end_turn"):
        self.parsed_output = parsed
        self.stop_reason = stop_reason

        class U:
            input_tokens, output_tokens = 120, 40

        self.usage = U()


class _Client:
    def __init__(self, resp):
        self.resp = resp
        self.kwargs = None

        class M:
            def parse(inner, **kw):
                self.kwargs = kw
                return self.resp

        self.messages = M()


def test_anthropic_llm_uses_parse_and_reports_usage():
    sub = SubScores(skills=1, seniority=1, location=1, interest=1, salary_company=1)
    parsed = JobScore(score=5, sub_scores=sub, matched_skills=[], missing_skills=[], red_flags=[],
                      one_line_reason="ok", low_confidence=False)  # fmt: skip
    client = _Client(_Resp(parsed))
    result = AnthropicLLM(client=client).structured(model="claude-sonnet-5-5", system="s", user="u",
                                                    schema=JobScore)  # fmt: skip
    assert client.kwargs["output_format"] is JobScore
    assert client.kwargs["output_config"] == {"effort": "low"}
    assert (result.usage.input_tokens, result.usage.output_tokens) == (120, 40)


def test_anthropic_llm_refusal_raises():
    with pytest.raises(LLMError, match="refusal"):
        AnthropicLLM(client=_Client(_Resp(None, "refusal"))).structured(
            model="m", system="s", user="u", schema=JobScore
        )


def test_cli_demo_run(capsys, tmp_path):
    assert main(["run", "--demo", "--top", "3", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "fetched 8 jobs" in out and "1. [" in out
    assert "email written to" in out and len(list(tmp_path.glob("*.html"))) == 1
