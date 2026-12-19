"""Adzuna search API (free tier). Keys come from ADZUNA_APP_ID / ADZUNA_APP_KEY only."""

import os
import urllib.parse

from agent.normalize import clean_text, parse_date
from agent.schemas import Job, Profile
from agent.sources.base import HttpGet, Source, get_json, http_get

API_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/1"


class AdzunaSource(Source):
    name = "adzuna"

    def __init__(self, country: str = "fr", get: HttpGet = http_get, env=None):
        super().__init__(get)
        env = os.environ if env is None else env
        self.country = country
        self.app_id = env.get("ADZUNA_APP_ID")
        self.app_key = env.get("ADZUNA_APP_KEY")

    @property
    def enabled(self) -> bool:
        return bool(self.app_id and self.app_key)

    def fetch(self, profile: Profile) -> list[Job]:
        if not self.enabled:
            return []
        jobs, seen = [], set()
        for title in profile.target_titles[:3]:
            params = {
                "app_id": self.app_id,
                "app_key": self.app_key,
                "what": title,
                "results_per_page": 50,
                "content-type": "application/json",
            }
            url = API_URL.format(country=self.country) + "?" + urllib.parse.urlencode(params)
            for item in get_json(self.get, url).get("results", []):
                if item["id"] not in seen:
                    seen.add(item["id"])
                    jobs.append(self._to_job(item))
        return jobs

    def _to_job(self, item: dict) -> Job:
        salary = None
        if item.get("salary_min") and item.get("salary_max"):
            salary = f"{int(item['salary_min']):,} - {int(item['salary_max']):,}"
        location = (item.get("location") or {}).get("display_name", "")
        return Job(
            id=f"adzuna-{item['id']}",
            source=self.name,
            url=item.get("redirect_url", ""),
            title=clean_text(item.get("title", "")),
            company=(item.get("company") or {}).get("display_name", ""),
            location=location,
            remote="remote" in f"{item.get('title', '')} {location}".lower(),
            salary=salary,
            description=clean_text(item.get("description", "")),
            posted_date=parse_date(item.get("created")),
        )
