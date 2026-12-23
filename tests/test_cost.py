import pytest

from agent.cost import BudgetExceeded, TokenBudget, call_cost, totals
from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources
from agent.llm import Usage
from agent.pipeline import run_pipeline
from agent.storage import Store


def test_call_cost_per_model():
    assert call_cost(Usage("claude-sonnet-5-5", 1_000_000, 100_000)) == pytest.approx(3.0)
    assert call_cost(Usage("claude-haiku-5-5", 1_000_000, 1_000_000)) == pytest.approx(0.6)


def test_totals():
    t = totals([Usage("claude-sonnet-5-5", 1000, 200), Usage("claude-haiku-5-5", 500, 100)])
    assert t["input_tokens"] == 1500 and t["output_tokens"] == 300
    assert t["cost_usd"] == pytest.approx(0.004 + 0.00005 + 0.00005)


def test_budget_uses_running_average():
    budget = TokenBudget(daily_limit=5_000)
    assert budget.can_afford()  # first call estimate 4000
    budget.record(Usage("m", 1_500, 500))
    assert budget.next_estimate() == 2_000 and budget.can_afford()
    budget.record(Usage("m", 1_500, 500))
    assert not budget.can_afford()
    with pytest.raises(BudgetExceeded):
        budget.check()


class FixedUsageLLM:
    """Demo answers, but every call reports 2000 tokens."""

    def __init__(self):
        self.inner = demo_llm()

    def structured(self, **kw):
        result = self.inner.structured(**kw)
        result.usage = Usage(result.usage.model, 1_800, 200)
        return result


def test_pipeline_stops_cleanly_at_the_limit():
    result = run_pipeline(
        demo_profile(),
        demo_sources(),
        FixedUsageLLM(),
        today=DEMO_TODAY,
        daily_token_limit=4_800,
        write_letters=False,
    )
    # call 1 (estimate 4000) and call 2 (estimate 2000) fit; a third would reach 6000
    assert result.budget_stopped is True
    assert len(result.scored) == 2
    assert result.totals["input_tokens"] + result.totals["output_tokens"] == 4_000


def test_run_totals_stored_and_counted_across_runs(tmp_path):
    store = Store(tmp_path / "j.sqlite")
    first = run_pipeline(demo_profile(), demo_sources(), demo_llm(), store=store, today=DEMO_TODAY)
    stats = store.run_stats(first.run_id)
    assert stats["cost_usd"] > 0 and stats["input_tokens"] > 0
    assert store.tokens_spent_today() == stats["input_tokens"] + stats["output_tokens"]
