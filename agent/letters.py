"""Cover letters: 150-200 words, in the job's language, in the candidate's tone."""

import json

from agent.llm import LLM, SCORING_MODEL, Usage
from agent.prompts import load_prompt
from agent.schemas import CoverLetter, Job, Profile

MIN_WORDS, MAX_WORDS = 150, 200
LANGUAGES = {"fr": "French", "en": "English"}
DEFAULT_PROMPT = "cover_letter_v1"


class LetterTooLong(ValueError):
    pass


def word_count(text: str) -> int:
    return len(text.split())


def letter_language(job: Job) -> str:
    return LANGUAGES.get(job.language or "", "English")


def build_letter_prompt(
    profile: Profile, job: Job, style_samples: list[str], feedback: str | None = None
) -> str:
    job_data = job.model_dump(mode="json", include={"title", "company", "location", "description"})
    parts = [
        f"<language>{letter_language(job)}</language>",
        "<profile>\n" + profile.model_dump_json(indent=1) + "\n</profile>",
        "<job_offer>\n" + json.dumps(job_data, ensure_ascii=False, indent=1) + "\n</job_offer>",
    ]
    if style_samples:
        samples = "\n\n".join(style_samples)
        parts.append(f"<writing_samples>\n{samples}\n</writing_samples>")
    if feedback:
        parts.append(f"<fix_previous_draft>\n{feedback}\n</fix_previous_draft>")
    return "\n\n".join(parts)


def write_letter(
    llm: LLM,
    profile: Profile,
    job: Job,
    style_samples: list[str] | None = None,
    feedback: str | None = None,
) -> tuple[CoverLetter, list[Usage]]:
    """Draft a letter; a draft over 200 words is regenerated once, then rejected."""
    prompt = load_prompt(DEFAULT_PROMPT)
    usages, note = [], feedback
    for _ in range(2):
        result = llm.structured(
            model=SCORING_MODEL,
            system=prompt.text,
            user=build_letter_prompt(profile, job, style_samples or [], note),
            schema=CoverLetter,
        )
        usages.append(result.usage)
        letter: CoverLetter = result.parsed
        words = word_count(letter.text)
        if words <= MAX_WORDS:
            return letter, usages
        note = f"The previous draft had {words} words. Keep it between 150 and 200 words."
    raise LetterTooLong(f"letter for {job.id} still over {MAX_WORDS} words after a retry")
