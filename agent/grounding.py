"""Grounding check: letters may only state facts that are in the profile."""

from dataclasses import dataclass, field

from agent.letters import write_letter
from agent.llm import EXTRACTION_MODEL, LLM, Usage
from agent.prompts import load_prompt
from agent.schemas import CoverLetter, GroundingReport, Job, Profile

MAX_TRIES = 2
DEFAULT_PROMPT = "grounding_v1"


def check_grounding(
    llm: LLM, profile: Profile, letter: CoverLetter
) -> tuple[GroundingReport, Usage]:
    prompt = load_prompt(DEFAULT_PROMPT)
    user = (
        "<profile>\n" + profile.model_dump_json(indent=1) + "\n</profile>\n\n"
        "<letter>\n" + letter.text + "\n</letter>"
    )
    result = llm.structured(
        model=EXTRACTION_MODEL, system=prompt.text, user=user, schema=GroundingReport
    )
    return result.parsed, result.usage


@dataclass
class GroundedLetter:
    letter: CoverLetter | None
    report: GroundingReport
    attempts: int
    usages: list[Usage] = field(default_factory=list)

    @property
    def grounded(self) -> bool:
        return self.letter is not None

    def check_result(self) -> dict:
        return {
            "grounded": self.grounded,
            "attempts": self.attempts,
            "unsupported_claims": self.report.unsupported_claims,
        }


def grounded_letter(
    llm: LLM,
    profile: Profile,
    job: Job,
    style_samples: list[str] | None = None,
    max_tries: int = MAX_TRIES,
) -> GroundedLetter:
    """Write, check, and regenerate with the flagged claims until clean or out of tries."""
    usages: list[Usage] = []
    feedback = None
    report = GroundingReport(unsupported_claims=[])
    for attempt in range(1, max_tries + 1):
        letter, letter_usages = write_letter(llm, profile, job, style_samples, feedback)
        report, check_usage = check_grounding(llm, profile, letter)
        usages += [*letter_usages, check_usage]
        if not report.unsupported_claims:
            return GroundedLetter(letter, report, attempt, usages)
        claims = "\n".join(f"- {c}" for c in report.unsupported_claims)
        feedback = f"Remove these claims, they are not in the profile:\n{claims}"
    return GroundedLetter(None, report, max_tries, usages)
