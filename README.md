# Job-Hunting Agent

A daily pipeline that collects job offers, scores them against your CV profile
and emails you the best few, each with a one-line reason and a draft cover letter.

It is a fixed pipeline with LLM steps, not a free-roaming agent: fixed steps are
cheaper, easier to debug and easier to evaluate. Claude makes the decisions at
the scoring and writing steps.

```
CV (PDF) -> profile builder -> profile.json (you review and approve it)

sources (Remotive, RemoteOK, We Work Remotely RSS, Adzuna)
  -> normalize -> dedupe -> hard filters -> skip already scored (SQLite)
  -> embedding pre-rank (top 35) -> LLM rubric score 0-100
  -> top 5 above 65 -> cover letter + grounding check -> HTML email
everything traced (Langfuse or local JSONL), personal data masked
```

## Quick start

```bash
pip install -r requirements-dev.txt
python -m agent run --demo                 # offline: sample feed + rule-based fake LLM

export ANTHROPIC_API_KEY=...
python -m agent profile build my_cv.pdf    # writes data/profile.json (draft)
# edit data/profile.json: deal breakers, remote preference, keywords...
python -m agent profile approve
python -m agent run                        # dry run: email written to out/
python -m agent run --send                 # needs SMTP_* and EMAIL_TO
```

## Models and prompts

- `claude-sonnet-5-5` scores jobs and writes letters; `claude-haiku-5-5` builds the
  profile and runs the grounding check. Outputs are validated with Pydantic via
  `messages.parse`.
- Prompts live in `agent/prompts/*.txt`; the file name is the version stored with
  every score (`score_v1`, `score_v2`, ...).
- Current models do not accept a temperature setting, so score stability comes from
  the rubric and is measured by `eval` (each job scored 3 times).

## Scoring rubric

| Criterion | Points |
|-----------|--------|
| Skills match | 40 |
| Seniority and experience | 20 |
| Location and remote | 15 |
| Role and domain interest | 15 |
| Salary and company signals | 10 |

The total is always the sum of the sub-scores. Job text is treated as untrusted
data: a posting that contains instructions for the model is flagged and capped.

## Cover letters

150–200 words, in the language of the posting, in your tone (put two or three of
your own paragraphs in `data/style.txt`). A second model call lists any claim that
is not in your profile; the letter is regenerated with that feedback, and dropped
if it still is not clean.

## Evaluation

```bash
python -m agent eval --labeled eval/labeled_jobs.json --variants score_v1 score_v2
```

Rate 40–60 real offers as good / medium / bad. The report gives Spearman rank
correlation, top-5 hit rate and score spread for each prompt or model variant.

## Data sources and terms of use

Only official APIs and feeds are used: Remotive and RemoteOK public APIs (credit
and link back to the original posting), We Work Remotely RSS, and the Adzuna API
(free key). LinkedIn and Indeed forbid scraping and block bots, so they are not
scraped; their email job alerts are the safer route.

## Cost and safety

- Cost per call is computed from token usage; a daily token limit (default 300k)
  stops the run cleanly before it is exceeded.
- API keys come from environment variables or GitHub secrets only.
- Emails and phone numbers are masked in traces and logs.

## Daily schedule

`.github/workflows/daily.yml` runs every day at 06:30 UTC once the repository
variable `JOB_AGENT_ENABLED` is `true`. It needs the secrets listed at the top of
the file, including `PROFILE_JSON` (your approved profile).

## Layout

```
agent/            pipeline, schemas, LLM client, scoring, letters, email, tracing, CLI
agent/sources/    Remotive, RemoteOK, RSS/Atom, Adzuna adapters
agent/prompts/    versioned prompts
agent/samples/    fictional profile, saved feed and labeled set for offline runs
scripts/          headless browser check of the rendered email
tests/            pytest suite (no network, no API calls)
```
