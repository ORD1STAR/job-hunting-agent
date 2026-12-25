"""Rubric-based job scoring with structured LLM output."""

import json
from dataclasses import dataclass

from agent.injection import INJECTION_SCORE_CAP, RED_FLAG, find_injection
from agent.llm import LLM, SCORING_MODEL, Usage
from agent.prompts import load_prompt
from agent.schemas import Job, JobScore, Profile

DEFAULT_PROMPT = "score_v1"


@dataclass
class ScoreOutcome:
    score: JobScore
    usage: Usage
    prompt_version: str
    model: str
    user_prompt: str


def build_prompt(profile: Profile, job: Job) -> str:
    fields = {"title", "company", "location", "remote", "salary", "description"}
    job_data = job.model_dump(mode="json", include=fields)
    return (
        "<profile>\n" + profile.model_dump_json(indent=1) + "\n</profile>\n\n"
        "<job_offer>\n" + json.dumps(job_data, ensure_ascii=False, indent=1) + "\n</job_offer>"
    )


def score_job(
    llm: LLM,
    profile: Profile,
    job: Job,
    prompt_version: str = DEFAULT_PROMPT,
    model: str = SCORING_MODEL,
) -> ScoreOutcome:
    prompt = load_prompt(prompt_version)
    user = build_prompt(profile, job)
    result = llm.structured(model=model, system=prompt.text, user=user, schema=JobScore)
    score: JobScore = result.parsed
    total = sum(score.sub_scores.model_dump().values())
    # the rubric is the contract: trust the sub-scores over a mis-added total
    if score.score != total:
        score = score.model_copy(update={"score": total})
    # a posting that tries to steer the model never profits from it
    if find_injection(f"{job.title} {job.description}"):
        flags = score.red_flags if RED_FLAG in score.red_flags else [*score.red_flags, RED_FLAG]
        score = score.model_copy(
            update={"score": min(score.score, INJECTION_SCORE_CAP), "red_flags": flags}
        )
    return ScoreOutcome(score, result.usage, prompt.version, model, user)
