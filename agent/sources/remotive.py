"""Remotive public API (remote jobs). Terms: link back to Remotive, no heavy polling."""

import urllib.parse

from agent.normalize import clean_text, parse_date
from agent.schemas import Job, Profile
from agent.sources.base import Source, get_json

API_URL = "https://remotive.com/api/remote-jobs"


class RemotiveSource(Source):
    name = "remotive"

    def fetch(self, profile: Profile) -> list[Job]:
        jobs, seen = [], set()
        for title in profile.target_titles[:3]:
            url = f"{API_URL}?{urllib.parse.urlencode({'search': title, 'limit': 50})}"
            for item in get_json(self.get, url).get("jobs", []):
                if item["id"] in seen:
                    continue
                seen.add(item["id"])
                jobs.append(self._to_job(item))
        return jobs

    def _to_job(self, item: dict) -> Job:
        return Job(
            id=f"remotive-{item['id']}",
            source=self.name,
            url=item["url"],
            title=item["title"],
            company=item.get("company_name", ""),
            location=item.get("candidate_required_location", ""),
            remote=True,
            salary=item.get("salary") or None,
            description=clean_text(item.get("description", "")),
            posted_date=parse_date(item.get("publication_date")),
        )
