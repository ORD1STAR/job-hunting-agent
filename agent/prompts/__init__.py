"""Versioned prompt files. The file stem is the version stored with every result."""

from dataclasses import dataclass
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Prompt:
    version: str
    text: str


def load_prompt(version: str) -> Prompt:
    path = PROMPT_DIR / f"{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"unknown prompt version: {version}")
    return Prompt(version=version, text=path.read_text(encoding="utf-8").strip())


def available(prefix: str) -> list[str]:
    return sorted(p.stem for p in PROMPT_DIR.glob(f"{prefix}_v*.txt"))
