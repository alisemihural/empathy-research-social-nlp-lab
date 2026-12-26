"""Embedding worker run in a separate process by the embedding notebooks.

Loading word2vec or GloVe takes several GB of memory; running the job in its own process
releases that memory as soon as the vectors are returned.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / (norm + 1e-12) if norm else vector


def _embed_static(texts: list[str], keyed_vectors: Any) -> np.ndarray:
    embeddings = []
    for text in texts:
        tokens = re.findall(r"\b\w+\b", str(text).lower())
        vectors = [keyed_vectors[token] for token in tokens if token in keyed_vectors]
        if vectors:
            embedding = _normalize(np.mean(vectors, axis=0))
        else:
            embedding = np.zeros(keyed_vectors.vector_size, dtype=np.float32)
        embeddings.append(np.asarray(embedding, dtype=np.float32))
    return np.vstack(embeddings)


def static_embed_worker(payload: dict[str, Any]) -> dict[str, np.ndarray]:
    """Load a gensim vector model and mean-pool each text's in-vocabulary tokens."""
    import gensim.downloader as api

    keyed_vectors = api.load(payload["model_name"])
    return {
        source: _embed_static(texts, keyed_vectors)
        for source, texts in payload["texts"].items()
    }
