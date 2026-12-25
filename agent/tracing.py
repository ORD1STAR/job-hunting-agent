"""One trace per daily run with child spans, sent to Langfuse or written as JSONL.

The pipeline only talks to `Trace`. Backends:
- `JsonlBackend`: one JSON line per run under `traces/` (default, works offline)
- `LangfuseBackend`: used when the `langfuse` package and its keys are present
"""

import json
import logging
import os
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from agent.mask import Masker

log = logging.getLogger(__name__)


class Span:
    def __init__(self, name: str, kind: str = "span", **attributes):
        self.name, self.kind = name, kind
        self.attributes = dict(attributes)
        self.start = time.perf_counter()
        self.seconds: float | None = None

    def set(self, **attributes) -> None:
        self.attributes.update(attributes)

    def end(self) -> None:
        self.seconds = round(time.perf_counter() - self.start, 4)

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "seconds": self.seconds, **self.attributes}


class Trace:
    def __init__(self, name: str, tags: list[str] | None = None, backend=None, masker=None):
        self.id = uuid.uuid4().hex
        self.name = name
        self.tags = list(tags or [])
        self.started_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.spans: list[Span] = []
        self.scores: dict[str, object] = {}
        self.backend = backend
        self.masker = masker or Masker()

    def add_tags(self, *tags: str) -> None:
        for tag in tags:
            if tag not in self.tags:
                self.tags.append(tag)

    @contextmanager
    def span(self, name: str, **attributes):
        span = Span(name, **attributes)
        try:
            yield span
        except Exception as err:
            span.set(error=f"{type(err).__name__}: {err}")
            raise
        finally:
            span.end()
            self.spans.append(span)

    def record(self, name: str, seconds: float, **attributes) -> None:
        """Add an already finished span (e.g. timed elsewhere)."""
        span = Span(name, **attributes)
        span.seconds = seconds
        self.spans.append(span)

    def generation(
        self, name: str, *, model: str, input: str, output: dict, usage, cost: float, **attributes
    ) -> None:
        """Record one LLM call: prompt, structured output, tokens, cost."""
        span = Span(
            name,
            kind="generation",
            model=model,
            input=input,
            output=output,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=round(cost, 6),
            **attributes,
        )
        span.end()
        self.spans.append(span)

    def score(self, name: str, value) -> None:
        self.scores[name] = value

    def to_dict(self) -> dict:
        """Export form; personal data is masked here, before anything leaves the process."""
        return self.masker.value(
            {
                "id": self.id,
                "name": self.name,
                "started_at": self.started_at,
                "tags": self.tags,
                "scores": self.scores,
                "spans": [s.to_dict() for s in self.spans],
            }
        )

    def flush(self) -> None:
        if self.backend is not None:
            self.backend.export(self)


class JsonlBackend:
    def __init__(self, directory: str | Path = "traces"):
        self.directory = Path(directory)

    def export(self, trace: Trace) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{trace.started_at[:10]}.jsonl"
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(trace.to_dict(), ensure_ascii=False, default=str) + "\n")
        return path


class LangfuseBackend:
    """Replays a finished trace into Langfuse (needs LANGFUSE_PUBLIC_KEY / SECRET_KEY)."""

    def __init__(self, client=None):
        if client is None:
            from langfuse import Langfuse

            client = Langfuse()
        self.client = client

    def export(self, trace: Trace) -> None:
        exported = trace.to_dict()
        lf_trace = self.client.trace(id=trace.id, name=trace.name, tags=exported["tags"])
        for data in exported["spans"]:
            if data["kind"] == "generation":
                lf_trace.generation(
                    name=data["name"],
                    model=data.get("model"),
                    input=data.get("input"),
                    output=data.get("output"),
                    usage={"input": data.get("input_tokens"), "output": data.get("output_tokens")},
                    metadata=data,
                )
            else:
                lf_trace.span(name=data["name"], metadata=data)
        for name, value in exported["scores"].items():
            if isinstance(value, int | float):
                lf_trace.score(name=name, value=value)
            else:
                lf_trace.update(metadata={name: value})
        self.client.flush()


def default_backend(env=None, trace_dir: str | Path = "traces"):
    env = os.environ if env is None else env
    if env.get("LANGFUSE_PUBLIC_KEY") and env.get("LANGFUSE_SECRET_KEY"):
        try:
            return LangfuseBackend()
        except ImportError:
            log.warning("LANGFUSE keys set but the langfuse package is missing, using JSONL")
    return JsonlBackend(trace_dir)
