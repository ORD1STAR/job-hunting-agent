# Features roadmap

Ordered from simplest to most complex. Each feature is checked off only when all
of its acceptance criteria hold and tests cover them.

## 1. Job text normalization
Clean job fields before anything else uses them.
- [x] HTML, entities and whitespace removed from descriptions
- [x] Language of the posting detected (en / fr / other) and stored on the job
- [x] Posted dates parsed from ISO, RFC 2822 and "3 days ago" forms

## 2. SQLite storage
Jobs, scores and runs in one SQLite file.
- [x] Tables for jobs, scores, runs and sent emails, created on first use
- [x] Jobs already scored on earlier days are skipped
- [x] Re-running the same day does not duplicate rows

## 3. RemoteOK source
- [x] Adapter for the RemoteOK JSON feed with the common `Job` schema
- [x] Tags are kept in the description so skills can match
- [x] Tested on a saved response, no network

## 4. RSS source
We Work Remotely and company career feeds.
- [x] Generic RSS/Atom adapter configured by feed URL
- [x] Company and title split from "Company: Title" item titles
- [x] Tested on saved RSS and Atom files

## 5. Adzuna source
- [x] Adapter for the Adzuna search API (country, keywords from target titles)
- [x] App id and key read from environment variables only; source disabled without them
- [x] Tested on a saved response

## 6. Source error isolation
One failing source never stops the run.
- [x] Each source runs in isolation; errors are logged with the source name
- [x] Per-source stats (count, error, seconds) are part of the run result
- [x] The run fails only when every source fails

## 7. Deduplication
- [x] Exact URL duplicates removed
- [x] Near duplicates by (company, title, location) similarity removed across sources
- [x] The copy with the longest description is kept

## 8. Hard filters
Cheap rules before spending tokens.
- [x] Postings older than 14 days, missing descriptions and excluded keywords are dropped
- [x] Location rules: remote-only profiles drop onsite jobs outside their location
- [x] Deal breakers from the profile are applied; each drop has a reason in the stats

## 9. Embedding pre-ranking
Keep the 30–40 most similar jobs before LLM scoring.
- [x] Multilingual sentence-transformers model when available
- [x] TF-IDF fallback when the model cannot be loaded (offline)
- [x] Only the top K by cosine similarity reach the scorer

## 10. Prompt versioning and injection guard
- [ ] Prompts live in `prompts/score_v1.txt` and carry a version string stored with each score
- [ ] Job text is wrapped as data and instruction-like text is flagged as a red flag
- [ ] A test job containing "ignore previous instructions" cannot raise its own score

## 11. Cost tracking and token budget
- [ ] Cost per call computed from token usage and per-model prices
- [ ] A daily token limit stops the run cleanly before it is exceeded
- [ ] Run totals (tokens, cost) are stored with the run

## 12. Top N selection
- [ ] The 5 best scores above a threshold (default 65) are kept
- [ ] Fewer than 5 are sent when fewer pass; the list is never padded
- [ ] Ties are broken by date, newest first

## 13. Cover letters
- [ ] 150–200 word letter in the language of the job post
- [ ] Style guided by sample paragraphs written by the user
- [ ] Letters longer than 200 words are rejected and regenerated once

## 14. Grounding check
- [ ] A check step lists claims in the letter that are not in the profile
- [ ] Letters with unsupported claims are regenerated (max 2 tries) or dropped
- [ ] The check result is stored with the letter

## 15. HTML email
- [ ] "Top N jobs for <date>" email with one card per job: title, company, score, reason, skills, link, letter
- [ ] Rendered with escaping so job text cannot inject HTML
- [ ] Headless browser check opens the rendered preview with no console errors

## 16. Email delivery
- [ ] SMTP sender (Gmail app password or any SMTP) configured from environment variables
- [ ] Dry-run mode writes the email to `out/` instead of sending
- [ ] Every sent email is saved in SQLite

## 17. Tracing
One trace per run with child spans.
- [ ] Spans: fetch.<source>, dedupe_filter, embed_rank, score.job, cover_letter.job, grounding_check, email_send
- [ ] Langfuse backend when the SDK and keys are present, local JSONL traces otherwise
- [ ] Tags: source, model, prompt version; final top scores attached to the trace

## 18. Personal data masking
- [ ] Phone numbers and emails from the CV are masked in traces and logs
- [ ] Masking applies to prompts and outputs before they leave the process
- [ ] Unit tests cover the masking rules

## 19. Evaluation
Check the scorer against your own ratings.
- [ ] Labeled set format (good / medium / bad) and an `eval` command
- [ ] Spearman correlation, top-5 hit rate and score stability (3 runs, spread)
- [ ] Two prompt versions or models can be compared in one report

## 20. Profile builder and daily schedule
- [ ] CV PDF → text → `profile.json` via the extraction model; the user edits and approves it
- [ ] `run` refuses an unapproved profile
- [ ] GitHub Actions workflow runs the pipeline daily with secrets for keys
