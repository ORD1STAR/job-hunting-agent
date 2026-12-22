"""Token costs and the daily token budget."""

from dataclasses import dataclass

from agent.llm import Usage

# USD per million tokens (input, output), Claude API list prices
PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-5": (4.00, 20.00),
}
DEFAULT_DAILY_TOKENS = 300_000
FIRST_CALL_ESTIMATE = 4_000


def call_cost(usage: Usage) -> float:
    price_in, price_out = PRICES.get(usage.model, PRICES["claude-sonnet-5-5"])
    return (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000


def totals(usages: list[Usage]) -> dict:
    return {
        "input_tokens": sum(u.input_tokens for u in usages),
        "output_tokens": sum(u.output_tokens for u in usages),
        "cost_usd": round(sum(call_cost(u) for u in usages), 6),
    }


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class TokenBudget:
    """Stops before a call that would push today's token count over the limit."""

    daily_limit: int = DEFAULT_DAILY_TOKENS
    spent: int = 0  # tokens already spent today, including earlier runs
    calls: int = 0
    run_tokens: int = 0

    def next_estimate(self) -> int:
        return self.run_tokens // self.calls if self.calls else FIRST_CALL_ESTIMATE

    def can_afford(self) -> bool:
        return self.spent + self.next_estimate() <= self.daily_limit

    def record(self, usage: Usage) -> None:
        tokens = usage.input_tokens + usage.output_tokens
        self.spent += tokens
        self.run_tokens += tokens
        self.calls += 1

    def check(self) -> None:
        if not self.can_afford():
            raise BudgetExceeded(
                f"daily token limit {self.daily_limit} reached ({self.spent} used)"
            )
