"""RemoteOK public JSON feed. Terms: credit RemoteOK and link to the original posting."""

from agent.normalize import clean_text, parse_date
from agent.schemas import Job, Profile
from agent.sources.base import Source, get_json

API_URL = "https://remoteok.com/api"


class RemoteOKSource(Source):
    name = "remoteok"

    def fetch(self, profile: Profile) -> list[Job]:
        items = get_json(self.get, API_URL)
        # the first element is a legal notice, not a job
        return [
            self._to_job(item)
            for item in items
            if isinstance(item, dict) and "id" in item and "position" in item
        ]

    def _to_job(self, item: dict) -> Job:
        tags = item.get("tags") or []
        description = clean_text(item.get("description", ""))
        if tags:
            description = f"{description} Tags: {', '.join(tags)}".strip()
        salary = None
        if item.get("salary_min") and item.get("salary_max"):
            salary = f"${item['salary_min']:,} - ${item['salary_max']:,}"
        return Job(
            id=f"remoteok-{item['id']}",
            source=self.name,
            url=item.get("url") or f"https://remoteok.com/remote-jobs/{item['id']}",
            title=item["position"],
            company=item.get("company", ""),
            location=item.get("location") or "Worldwide",
            remote=True,
            salary=salary,
            description=description,
            posted_date=parse_date(item.get("date") or item.get("epoch")),
        )
