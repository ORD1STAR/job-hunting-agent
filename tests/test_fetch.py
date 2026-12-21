import logging

import pytest

from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources
from agent.fetch import AllSourcesFailed, fetch_all
from agent.pipeline import run_pipeline
from agent.sources.base import Source


class Broken(Source):
    name = "broken"

    def fetch(self, profile):
        raise ConnectionError("timed out")


def test_failing_source_is_isolated(caplog):
    with caplog.at_level(logging.WARNING):
        jobs, stats = fetch_all(demo_profile(), [Broken(), *demo_sources()])
    assert len(jobs) == 8
    assert stats["broken"].error == "ConnectionError: timed out" and stats["broken"].count == 0
    assert stats["remotive"].count == 8 and stats["remotive"].error is None
    assert stats["remotive"].seconds >= 0
    assert "source broken failed" in caplog.text


def test_run_fails_only_when_every_source_fails():
    with pytest.raises(AllSourcesFailed, match="broken"):
        fetch_all(demo_profile(), [Broken(), Broken()])


def test_pipeline_reports_source_stats():
    result = run_pipeline(demo_profile(), [Broken(), *demo_sources()], demo_llm(), today=DEMO_TODAY)
    assert result.source_stats["broken"].error
    assert len(result.scored) == 4
