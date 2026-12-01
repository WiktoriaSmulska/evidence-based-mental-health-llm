"""LangChain-compatible sentence-transformer embeddings for EmpathyRAG.

The earlier prototype wrapped ``langchain_community.embeddings
.HuggingFaceEmbeddings``, which crashed on this Windows environment while
constructing the model.  The maintained ``langchain-huggingface`` integration is
stable here and is now the only implementation used; the class below keeps the
project's constructor signature so call sites do not depend on LangChain
internals.

Import order matters: ``config`` imports torch first, and torch must initialise
before transformers/sentence-transformers on this platform.
"""

from __future__ import annotations

import config  # noqa: F401 - imported for the torch/device initialisation order

from langchain_huggingface import HuggingFaceEmbeddings


class SentenceTransformerEmbeddings(HuggingFaceEmbeddings):
    """Thin subclass with EmpathyRAG defaults for model, device, and batching."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        normalize_embeddings: bool = True,
        batch_size: int = 64,
    ):
        super().__init__(
            model_name=model_name or config.EMBEDDING_MODEL,
            model_kwargs={"device": device or config.DEVICE},
            encode_kwargs={
                "normalize_embeddings": bool(normalize_embeddings),
                "batch_size": int(batch_size),
            },
        )
