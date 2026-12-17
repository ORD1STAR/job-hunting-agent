"""Generic RSS / Atom adapter (We Work Remotely, company career feeds)."""

import hashlib
import xml.etree.ElementTree as ET

from agent.normalize import clean_text, parse_date
from agent.schemas import Job, Profile
from agent.sources.base import HttpGet, Source, http_get

ATOM = "{http://www.w3.org/2005/Atom}"
WWR_FEEDS = [
    "https://weworkremotely.com/categories/remote-back-end-programming-jobs.rss",
    "https://weworkremotely.com/categories/remote-full-stack-programming-jobs.rss",
]


def split_company_title(text: str) -> tuple[str, str]:
    """'Acme: Backend Engineer' -> ('Acme', 'Backend Engineer'); no colon -> ('', text)."""
    if ":" in text:
        company, title = text.split(":", 1)
        return company.strip(), title.strip()
    return "", text.strip()


class RssSource(Source):
    def __init__(self, feeds: list[str] | None = None, name: str = "rss", get: HttpGet = http_get):
        super().__init__(get)
        self.feeds = feeds or WWR_FEEDS
        self.name = name

    def fetch(self, profile: Profile) -> list[Job]:
        jobs = []
        for feed in self.feeds:
            jobs.extend(self.parse(self.get(feed)))
        return jobs

    def parse(self, xml_text: str) -> list[Job]:
        root = ET.fromstring(xml_text)
        if root.tag == f"{ATOM}feed":
            return [self._atom(entry) for entry in root.iter(f"{ATOM}entry")]
        return [self._rss(item) for item in root.iter("item")]

    def _job(self, raw_title, link, description, posted, region="") -> Job:
        company, title = split_company_title(clean_text(raw_title))
        digest = hashlib.sha1(link.encode()).hexdigest()[:12]
        return Job(
            id=f"{self.name}-{digest}",
            source=self.name,
            url=link,
            title=title,
            company=company,
            location=clean_text(region) or "Remote",
            remote=True,
            description=clean_text(description),
            posted_date=parse_date(posted),
        )

    def _rss(self, item) -> Job:
        return self._job(
            item.findtext("title", ""),
            item.findtext("link", "").strip(),
            item.findtext("description", ""),
            item.findtext("pubDate"),
            item.findtext("region", ""),
        )

    def _atom(self, entry) -> Job:
        link = entry.find(f"{ATOM}link")
        content = entry.findtext(f"{ATOM}content") or entry.findtext(f"{ATOM}summary", "")
        return self._job(
            entry.findtext(f"{ATOM}title", ""),
            link.get("href", "") if link is not None else "",
            content,
            entry.findtext(f"{ATOM}updated") or entry.findtext(f"{ATOM}published"),
        )
