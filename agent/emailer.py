"""HTML email: one card per selected job. All job text is escaped."""

from datetime import date
from html import escape
from urllib.parse import urlsplit

from agent.schemas import CoverLetter, ScoredJob

STYLE = {
    "body": "margin:0;padding:24px;background:#f4f5f7;font-family:Segoe UI,Arial,sans-serif;"
    "color:#1d2330;",
    "card": "background:#fff;border:1px solid #dde1e8;border-radius:10px;padding:16px;"
    "margin:0 0 16px;",
    "badge": "display:inline-block;min-width:44px;padding:4px 8px;border-radius:6px;"
    "background:#0f7b4f;color:#fff;font-weight:700;text-align:center;",
    "muted": "color:#5b6475;font-size:14px;",
    "link": "display:inline-block;margin-top:8px;padding:8px 14px;border-radius:6px;"
    "background:#1d4ed8;color:#fff;text-decoration:none;",
    "letter": "white-space:pre-wrap;background:#f8f9fb;border-radius:6px;padding:12px;"
    "font-size:14px;line-height:1.5;",
}


def safe_url(url: str) -> str:
    """Only http(s) links survive; anything else (javascript:, data:) becomes '#'."""
    return url if urlsplit(url).scheme in ("http", "https") else "#"


def subject_for(run_date: date, count: int) -> str:
    return f"Top {count} jobs for {run_date.day} {run_date.strftime('%b')}"


def _skills(label: str, skills: list[str]) -> str:
    if not skills:
        return ""
    return f'<p style="{STYLE["muted"]}"><b>{label}:</b> {escape(", ".join(skills))}</p>'


def render_card(item: ScoredJob, letter: CoverLetter | None) -> str:
    job, r = item.job, item.result
    flags = "".join(f"<li>{escape(f)}</li>" for f in r.red_flags)
    letter_html = ""
    if letter is not None:
        letter_html = (
            f"<details><summary>Cover letter ({escape(letter.language)})</summary>"
            f'<div style="{STYLE["letter"]}">{escape(letter.text)}</div></details>'
        )
    return (
        f'<div class="job-card" style="{STYLE["card"]}">'
        f'<table width="100%"><tr><td><h2 style="margin:0;font-size:18px">{escape(job.title)}</h2>'
        f'<div style="{STYLE["muted"]}">{escape(job.company)} · {escape(job.location)}</div></td>'
        f'<td align="right"><span class="score" style="{STYLE["badge"]}">{r.score}</span></td>'
        f"</tr></table>"
        f"<p>{escape(r.one_line_reason)}</p>"
        + _skills("Matched", r.matched_skills)
        + _skills("Missing", r.missing_skills)
        + (f'<ul style="color:#b3261e">{flags}</ul>' if flags else "")
        + f'<a style="{STYLE["link"]}" href="{escape(safe_url(job.url), quote=True)}">Apply</a>'
        + letter_html
        + "</div>"
    )


def render_email(
    top: list[ScoredJob], letters: dict[str, CoverLetter], run_date: date
) -> tuple[str, str]:
    subject = subject_for(run_date, len(top))
    if top:
        cards = "".join(render_card(item, letters.get(item.job.id)) for item in top)
    else:
        cards = f'<p style="{STYLE["muted"]}">No job passed the threshold today.</p>'
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{escape(subject)}</title></head>"
        f'<body style="{STYLE["body"]}"><div style="max-width:680px;margin:0 auto">'
        f'<h1 style="font-size:22px">{escape(subject)}</h1>{cards}'
        f'<p style="{STYLE["muted"]}">Scores are drafts from an automated pipeline. '
        "Read each offer before applying.</p></div></body></html>"
    )
    return subject, html
