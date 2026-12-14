# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0
# as shown at https://oss.oracle.com/licenses/upl/.
# Modified by palak: fastembed (ONNX Runtime) instead of sentence-transformers, no PyTorch.
"""MiniLM embedder: 384-dim float32 vectors aligned to the schema, computed with fastembed."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DIM = 384


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    # Downloaded once on first use. fastembed caches it in FASTEMBED_CACHE_PATH if set,
    # otherwise in a folder under the system temp directory.
    return TextEmbedding(model_name=os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL))


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize each row, so cosine distance matches the stored vectors."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)


def embed(text: str) -> np.ndarray:
    """One text to a float32 vector of shape (384,)."""
    return embed_batch([text])[0]


def embed_batch(texts: list[str]) -> np.ndarray:
    """Many texts to a float32 array of shape (len(texts), 384)."""
    if not texts:
        return np.empty((0, DEFAULT_DIM), dtype=np.float32)
    vectors = np.stack(list(_model().embed(texts)))
    if vectors.shape[1] != DEFAULT_DIM:
        raise ValueError(
            f"Embedding model returned {vectors.shape[1]} dims, but the schema expects "
            f"{DEFAULT_DIM}. Use a {DEFAULT_DIM}-dim model in EMBEDDING_MODEL."
        )
    return _normalize(vectors.astype(np.float32, copy=False))
