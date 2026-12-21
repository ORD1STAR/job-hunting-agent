"""Embedding pre-ranking: keep only the jobs most similar to the profile.

A multilingual sentence-transformers model handles French and English offers.
When it cannot be loaded (offline, not installed), TF-IDF cosine similarity is
used instead so the pipeline still runs.
"""

import logging
from typing import Protocol

import numpy as np

from agent.schemas import Job, Profile

log = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_TOP_K = 35


class Embedder(Protocol):
    name: str

    def similarities(self, query: str, docs: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    name = "tfidf"

    def similarities(self, query: str, docs: list[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        if not docs:
            return np.zeros(0)
        matrix = TfidfVectorizer(sublinear_tf=True).fit_transform([query, *docs])
        return cosine_similarity(matrix[0], matrix[1:]).ravel()


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.name = model_name

    def similarities(self, query: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros(0)
        vectors = self.model.encode([query, *docs], normalize_embeddings=True)
        return vectors[1:] @ vectors[0]


def get_embedder(model_name: str = DEFAULT_MODEL, loader=SentenceTransformerEmbedder) -> Embedder:
    try:
        return loader(model_name)
    except Exception as err:  # noqa: BLE001 - any load failure falls back to TF-IDF
        log.warning("embedding model unavailable (%s), using TF-IDF", err)
        return TfidfEmbedder()


def profile_text(profile: Profile) -> str:
    parts = [
        profile.summary,
        " ".join(profile.target_titles),
        " ".join(profile.skill_names()),
        " ".join(profile.industries),
        " ".join(profile.nice_to_have_keywords),
    ]
    return " ".join(p for p in parts if p)


def job_text(job: Job) -> str:
    return f"{job.title} {job.company} {job.description[:2000]}"


def pre_rank(
    profile: Profile, jobs: list[Job], embedder: Embedder, k: int = DEFAULT_TOP_K
) -> list[tuple[Job, float]]:
    """Top k jobs by cosine similarity to the profile, most similar first."""
    sims = embedder.similarities(profile_text(profile), [job_text(j) for j in jobs])
    order = np.argsort(-sims, kind="stable")[:k]
    return [(jobs[i], float(sims[i])) for i in order]
