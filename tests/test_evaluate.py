import itertools
import json

import pytest

from agent.cli import main
from agent.demo import SAMPLES, demo_llm, demo_profile, keyword_score
from agent.evaluate import (
    Variant,
    compare,
    evaluate_variant,
    load_labeled,
    report_markdown,
    spearman,
    top_k_hit_rate,
)
from agent.llm import FakeLLM


def test_spearman_known_values():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert spearman([0, 0, 2, 2], [10, 20, 30, 40]) == pytest.approx(0.894, abs=1e-3)
    assert spearman([1, 1, 1], [1, 2, 3]) == 0.0


def test_top_k_hit_rate():
    labels = ["good", "bad", "good", "medium", "good"]
    scores = [90, 95, 40, 80, 70]
    # model top 2 = indexes 1, 0 -> one good of min(2, 3) = 2
    assert top_k_hit_rate(labels, scores, k=2) == 0.5
    assert top_k_hit_rate(["bad"], [1]) == 0.0


def test_load_labeled_validates_labels(tmp_path):
    assert len(load_labeled(SAMPLES / "labeled_jobs.json")) == 8
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            [
                {
                    "job": {"id": "1", "source": "s", "url": "u", "title": "t", "company": "c"},
                    "label": "great",
                }
            ]
        )
    )
    with pytest.raises(ValueError, match="great"):
        load_labeled(bad)


def test_demo_scorer_agrees_with_labels_and_is_stable():
    labeled = load_labeled(SAMPLES / "labeled_jobs.json")
    result = evaluate_variant(demo_llm(), demo_profile(), labeled, Variant("v1"), repeats=3)
    assert result["spearman"] > 0.5
    assert result["top5_hit_rate"] == 1.0
    assert result["mean_spread"] == 0 and result["max_spread"] == 0


def test_spread_measures_instability():
    jitter = itertools.cycle([0, 6, -3, 2])  # length != number of jobs

    def noisy(system, user):
        score = keyword_score(system, user)
        new_skills = max(0, min(40, score.sub_scores.skills + next(jitter)))
        sub = score.sub_scores.model_copy(update={"skills": new_skills})
        return score.model_copy(update={"sub_scores": sub})

    labeled = load_labeled(SAMPLES / "labeled_jobs.json")[:3]
    result = evaluate_variant(FakeLLM({"JobScore": noisy}), demo_profile(), labeled, Variant("n"))
    assert result["max_spread"] > 0


def test_compare_two_prompt_versions_and_report(tmp_path):
    labeled = load_labeled(SAMPLES / "labeled_jobs.json")
    llm = demo_llm()
    results = compare(
        llm,
        demo_profile(),
        labeled,
        [Variant("v1", "score_v1"), Variant("v2", "score_v2")],
        repeats=1,
    )
    assert [r["prompt_version"] for r in results] == ["score_v1", "score_v2"]
    systems = [c["system"] for c in llm.calls]
    assert any("nice-to-haves" in s for s in systems)  # v2 prompt was sent
    assert any("nice-to-haves" not in s for s in systems)  # and v1
    text = report_markdown(results)
    assert "| v1 | score_v1 |" in text and "Best variant" in text


def test_eval_cli_demo(tmp_path, capsys):
    out = tmp_path / "report.md"
    assert main(["eval", "--demo", "--repeats", "1", "--out", str(out)]) == 0
    assert "score_v2" in out.read_text(encoding="utf-8")
