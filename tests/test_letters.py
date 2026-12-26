import pytest

from agent.demo import DEMO_TODAY, demo_llm, demo_profile, demo_sources, demo_style
from agent.letters import (
    MAX_WORDS,
    MIN_WORDS,
    LetterTooLong,
    build_letter_prompt,
    word_count,
    write_letter,
)
from agent.llm import FakeLLM
from agent.pipeline import run_pipeline
from agent.schemas import CoverLetter, Job
from agent.storage import Store


def job(language="en"):
    return Job(
        id="j",
        source="s",
        url="u",
        title="Backend Engineer",
        company="Fintrail",
        description="Python APIs",
        language=language,
    )


def test_letter_language_follows_job():
    llm = demo_llm()
    fr, _ = write_letter(llm, demo_profile(), job("fr"))
    en, _ = write_letter(llm, demo_profile(), job("en"))
    assert fr.language == "French" and "Bonjour" in fr.text
    assert en.language == "English" and "Dear Fintrail team" in en.text
    for letter in (fr, en):
        assert MIN_WORDS <= word_count(letter.text) <= MAX_WORDS, word_count(letter.text)


def test_style_samples_go_into_the_prompt():
    prompt = build_letter_prompt(demo_profile(), job(), demo_style())
    assert "<writing_samples>" in prompt and "boring parts" in prompt
    assert "<language>English</language>" in prompt


def test_too_long_letter_regenerated_once_then_rejected():
    drafts = iter([" ".join(["word"] * 260), " ".join(["word"] * 170)])
    llm = FakeLLM({"CoverLetter": lambda s, u: CoverLetter(text=next(drafts), language="English")})
    letter, usages = write_letter(llm, demo_profile(), job())
    assert word_count(letter.text) == 170 and len(usages) == 2
    assert "260 words" in llm.calls[1]["user"]

    always_long = FakeLLM(
        {"CoverLetter": lambda s, u: CoverLetter(text="w " * 300, language="English")}
    )
    with pytest.raises(LetterTooLong):
        write_letter(always_long, demo_profile(), job())


def test_pipeline_writes_letters_for_top_jobs(tmp_path):
    store = Store(tmp_path / "j.sqlite")
    result = run_pipeline(
        demo_profile(),
        demo_sources(),
        demo_llm(),
        store=store,
        today=DEMO_TODAY,
        style_samples=demo_style(),
    )
    assert set(result.letters) == {s.job.id for s in result.top}
    assert store.count("letters") == len(result.top)
    assert "Fintrail" in store.get_letter("remotive-1001")["text"]


def test_cli_loads_style_file(tmp_path):
    from agent.cli import load_style

    style = tmp_path / "style.txt"
    style.write_text("First paragraph.\n\nSecond paragraph.\n", encoding="utf-8")
    assert load_style(style) == ["First paragraph.", "Second paragraph."]
    assert load_style(tmp_path / "missing.txt") == []
