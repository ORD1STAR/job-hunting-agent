"""Check the scorer against your own ratings.

Labeled set: JSON list of {"job": {...Job fields...}, "label": "good" | "medium" | "bad"}.
Metrics per variant (prompt version + model):
- Spearman rank correlation between your labels and the model scores
- top-5 hit rate: share of your "good" jobs that land in the model's top 5
- stability: each job scored N times, spread = max - min score
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agent.llm import LLM, SCORING_MODEL
from agent.schemas import Job, Profile
from agent.score import score_job

LABEL_VALUE = {"bad": 0, "medium": 1, "good": 2}


@dataclass
class LabeledJob:
    job: Job
    label: str


@dataclass
class Variant:
    name: str
    prompt_version: str = "score_v1"
    model: str = SCORING_MODEL


def load_labeled(path: str | Path) -> list[LabeledJob]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for item in items:
        if item["label"] not in LABEL_VALUE:
            raise ValueError(f"unknown label {item['label']!r} (use good, medium or bad)")
        out.append(LabeledJob(Job.model_validate(item["job"]), item["label"]))
    return out


def _ranks(values) -> np.ndarray:
    """Average ranks (ties share the mean rank), 1-based."""
    values = np.asarray(values, dtype=float)
    order = values.argsort(kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(1, len(values) + 1)
    for v in np.unique(values):
        mask = values == v
        ranks[mask] = ranks[mask].mean()
    return ranks


def spearman(x, y) -> float:
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def top_k_hit_rate(labels: list[str], scores: list[float], k: int = 5) -> float:
    good = {i for i, label in enumerate(labels) if label == "good"}
    if not good:
        return 0.0
    top = set(np.argsort(-np.asarray(scores), kind="stable")[:k].tolist())
    return len(good & top) / min(k, len(good))


def evaluate_variant(
    llm: LLM, profile: Profile, labeled: list[LabeledJob], variant: Variant, repeats: int = 3
) -> dict:
    runs = [
        [
            score_job(llm, profile, item.job, variant.prompt_version, variant.model).score.score
            for item in labeled
        ]
        for _ in range(repeats)
    ]
    per_job = np.array(runs).T  # jobs x repeats
    mean_scores = per_job.mean(axis=1)
    labels = [item.label for item in labeled]
    spread = per_job.max(axis=1) - per_job.min(axis=1)
    return {
        "variant": variant.name,
        "prompt_version": variant.prompt_version,
        "model": variant.model,
        "n": len(labeled),
        "spearman": round(spearman([LABEL_VALUE[x] for x in labels], mean_scores), 3),
        "top5_hit_rate": round(top_k_hit_rate(labels, mean_scores.tolist()), 3),
        "mean_spread": round(float(spread.mean()), 2),
        "max_spread": int(spread.max()) if len(spread) else 0,
    }


def compare(
    llm: LLM, profile: Profile, labeled: list[LabeledJob], variants: list[Variant], repeats: int = 3
) -> list[dict]:
    return [evaluate_variant(llm, profile, labeled, v, repeats) for v in variants]


def report_markdown(results: list[dict]) -> str:
    lines = [
        "# Scorer evaluation",
        "",
        "| Variant | Prompt | Model | n | Spearman | Top-5 hit rate | Mean spread | Max spread |",
        "|---------|--------|-------|---|----------|----------------|-------------|------------|",
    ]
    for r in results:
        cells = [
            r["variant"],
            r["prompt_version"],
            r["model"],
            r["n"],
            f"{r['spearman']:.3f}",
            f"{r['top5_hit_rate']:.0%}",
            r["mean_spread"],
            r["max_spread"],
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    best = max(results, key=lambda r: (r["spearman"], r["top5_hit_rate"]))
    lines += ["", f"Best variant: **{best['variant']}** (highest Spearman, then hit rate)."]
    return "\n".join(lines) + "\n"
