import json

import pytest

from agent.cli import main
from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources
from agent.llm import Usage
from agent.pipeline import run_pipeline
from agent.tracing import JsonlBackend, LangfuseBackend, Trace, default_backend


def run_demo(**kw):
    return run_pipeline(demo_profile(), demo_sources(), demo_llm(), today=DEMO_TODAY, **kw)


def test_pipeline_spans():
    trace = run_demo().trace
    names = [s.name for s in trace.spans]
    for expected in (
        "fetch.remotive",
        "dedupe_filter",
        "embed_rank",
        "score.job",
        "cover_letter.job",
        "grounding_check",
    ):
        assert expected in names, expected
    assert names.count("score.job") == 4


def test_generation_records_prompt_tokens_cost():
    trace = run_demo().trace
    gen = next(s for s in trace.spans if s.name == "score.job").to_dict()
    assert gen["kind"] == "generation" and gen["model"] == "claude-sonnet-5-5"
    assert "<job_offer>" in gen["input"] and "score" in gen["output"]
    assert gen["input_tokens"] > 0 and gen["cost_usd"] > 0
    assert gen["prompt_version"] == "score_v1"


def test_tags_and_scores():
    result = run_demo()
    trace = result.trace
    assert {"source:remotive", "prompt:score_v1", "model:claude-sonnet-5-5"} <= set(trace.tags)
    assert trace.scores["top_scores"] == [s.result.score for s in result.top]


def test_span_records_errors():
    trace = Trace("t")
    with pytest.raises(ValueError), trace.span("boom"):
        raise ValueError("bad")
    assert trace.spans[0].to_dict()["error"] == "ValueError: bad"


def test_jsonl_backend_and_cli(tmp_path):
    traces = tmp_path / "traces"
    assert main(["run", "--demo", "--out", str(tmp_path / "out"), "--traces", str(traces)]) == 0
    files = list(traces.glob("*.jsonl"))
    assert len(files) == 1
    data = json.loads(files[0].read_text(encoding="utf-8").splitlines()[0])
    assert "email_send" in [s["name"] for s in data["spans"]]


def test_default_backend_selection(tmp_path):
    assert isinstance(default_backend(env={}, trace_dir=tmp_path), JsonlBackend)
    keys = {"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk"}
    # langfuse is not installed here: keys alone must not break the run
    backend = default_backend(env=keys, trace_dir=tmp_path)
    assert isinstance(backend, JsonlBackend | LangfuseBackend)


class FakeLangfuse:
    def __init__(self):
        self.events = []

    def trace(self, **kw):
        self.events.append(("trace", kw["name"]))
        return self

    def generation(self, **kw):
        self.events.append(("generation", kw["name"], kw["usage"]))

    def span(self, **kw):
        self.events.append(("span", kw["name"]))

    def score(self, **kw):
        self.events.append(("score", kw["name"], kw["value"]))

    def update(self, **kw):
        self.events.append(("update", list(kw["metadata"])))

    def flush(self):
        self.events.append(("flush",))


def test_langfuse_backend_replays_trace():
    client = FakeLangfuse()
    trace = Trace("daily_run", backend=LangfuseBackend(client=client))
    with trace.span("dedupe_filter"):
        pass
    trace.generation(
        "score.job", model="m", input="p", output={}, usage=Usage("m", 10, 2), cost=0.1
    )
    trace.score("cost_usd", 0.1)
    trace.score("top_scores", [80, 70])
    trace.flush()
    kinds = [e[0] for e in client.events]
    assert kinds == ["trace", "span", "generation", "score", "update", "flush"]
    assert client.events[2][2] == {"input": 10, "output": 2}
