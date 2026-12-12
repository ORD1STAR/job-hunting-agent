# Job-Hunting Agent

A daily pipeline that collects job offers, scores them against your CV profile
and emails you the best few with a short reason and a draft cover letter.

It is a fixed pipeline with LLM steps, not a free-roaming agent: fixed steps are
cheaper, easier to debug and easier to evaluate. Claude makes the decisions at
the scoring and writing steps.

## Quick start

```bash
pip install -r requirements-dev.txt
python -m agent run --demo          # offline: sample feed + rule-based fake LLM
export ANTHROPIC_API_KEY=...
python -m agent run --profile data/profile.json
```

## Models

- `claude-sonnet-5-5` for scoring and writing
- `claude-haiku-5-5` for extraction

Outputs are validated against Pydantic schemas with `messages.parse`.

## Layout

```
agent/          pipeline, schemas, LLM client, scoring, sources, CLI
agent/samples/  fictional profile and a saved job feed for offline runs
tests/          pytest suite (no network, no API calls)
```
