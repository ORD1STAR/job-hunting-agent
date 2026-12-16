from datetime import date

import pytest

from agent.normalize import clean_text, detect_language, normalize_job, parse_date
from agent.schemas import Job

TODAY = date(2026, 10, 29)


def test_clean_text():
    assert clean_text("<p>Python&nbsp;&amp;\n\n<b>SQL</b> </p>") == "Python & SQL"
    assert clean_text(None) == ""


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("We are looking for a backend engineer and you will work with our team", "en"),
        ("Nous recherchons un développeur pour rejoindre une équipe avec des projets", "fr"),
        ("Python Django", "other"),
        ("Wir suchen einen Entwickler für unser Team in Berlin", "other"),
    ],
)
def test_detect_language(text, lang):
    assert detect_language(text) == lang


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-10-27T09:00:00", date(2026, 10, 27)),
        ("2026-10-27T09:00:00Z", date(2026, 10, 27)),
        ("Mon, 26 Oct 2026 08:00:00 +0000", date(2026, 10, 26)),
        ("3 days ago", date(2026, 10, 26)),
        ("2 weeks ago", date(2026, 10, 15)),
        ("5 hours ago", TODAY),
        ("yesterday", date(2026, 10, 28)),
        ("", None),
        ("soon", None),
        (None, None),
    ],
)
def test_parse_date(raw, expected):
    assert parse_date(raw, today=TODAY) == expected


def test_normalize_job_fills_language():
    job = Job(
        id="1",
        source="x",
        url="u",
        title=" <b>Développeur</b> Python ",
        company="A&amp;B",
        description="<p>Nous cherchons un développeur avec des bases solides pour la équipe</p>",
    )
    out = normalize_job(job)
    assert out.title == "Développeur Python" and out.company == "A&B"
    assert out.language == "fr"
    assert "<p>" not in out.description
