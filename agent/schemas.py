"""Pydantic models for every input and output of the pipeline."""

from datetime import date

from pydantic import BaseModel, Field


class Skill(BaseModel):
    name: str
    level: str = Field(description="strong, medium or basic")


class Profile(BaseModel):
    """User-approved profile: the single source of truth for scoring and letters."""

    name: str
    summary: str
    target_titles: list[str]
    years_experience: float
    seniority: str
    skills: list[Skill]
    languages: list[str]
    location: str
    remote_preference: str = Field(description="remote, hybrid, onsite or any")
    willing_to_relocate: bool = False
    industries: list[str] = []
    education: list[str] = []
    nice_to_have_keywords: list[str] = []
    deal_breakers: list[str] = []
    min_salary: int | None = None
    approved: bool = Field(
        default=False, description="set by the user after review, never by the model"
    )

    def skill_names(self) -> list[str]:
        return [s.name for s in self.skills]


class Job(BaseModel):
    id: str
    source: str
    url: str
    title: str
    company: str
    location: str = ""
    remote: bool = False
    salary: str | None = None
    description: str = ""
    posted_date: date | None = None
    language: str | None = None


class SubScores(BaseModel):
    skills: int = Field(ge=0, le=40)
    seniority: int = Field(ge=0, le=20)
    location: int = Field(ge=0, le=15)
    interest: int = Field(ge=0, le=15)
    salary_company: int = Field(ge=0, le=10)


class JobScore(BaseModel):
    score: int = Field(ge=0, le=100)
    sub_scores: SubScores
    matched_skills: list[str]
    missing_skills: list[str]
    red_flags: list[str]
    one_line_reason: str
    low_confidence: bool = Field(description="true when the description is too short to judge")


class ScoredJob(BaseModel):
    job: Job
    result: JobScore


class CoverLetter(BaseModel):
    text: str = Field(description="the letter body, 150 to 200 words")
    language: str = Field(description="language the letter is written in")


class GroundingReport(BaseModel):
    unsupported_claims: list[str] = Field(
        description="claims in the letter that the profile does not support"
    )
