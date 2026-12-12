"""Source adapter interface: every source turns its feed into `Job` objects."""

import json
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable

from agent.schemas import Job, Profile

USER_AGENT = "job-hunting-agent/0.1 (personal use)"

HttpGet = Callable[[str], str]


def http_get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def get_json(get: HttpGet, url: str):
    return json.loads(get(url))


class Source(ABC):
    name: str = "source"

    def __init__(self, get: HttpGet = http_get):
        self.get = get

    @abstractmethod
    def fetch(self, profile: Profile) -> list[Job]:
        """Jobs that may match the profile."""
