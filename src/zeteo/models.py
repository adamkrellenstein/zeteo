"""Model download, caching, and loading utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

log = logging.getLogger(__name__)

# Pinned model identifiers
BGEM3_REPO = "BAAI/bge-m3"
JINA_COLBERT_REPO = "jinaai/jina-colbert-v2"


@dataclass(frozen=True)
class ModelInfo:
    repo_id: str
    revision: str | None  # None = latest at pin time
    description: str


MODELS = {
    "bge-m3": ModelInfo(
        repo_id=BGEM3_REPO,
        revision=None,
        description="BGE-M3: dense, sparse, and ColBERT in one model",
    ),
    "jina-colbert-v2": ModelInfo(
        repo_id=JINA_COLBERT_REPO,
        revision=None,
        description="Jina ColBERT v2: late-interaction reranker",
    ),
}


def ensure_model(name: str, cache_dir: Path | None = None) -> Path:
    """Download a model if not cached and return its local path."""
    info = MODELS[name]
    log.info("Ensuring model %s (%s)", name, info.repo_id)
    local_dir = snapshot_download(
        repo_id=info.repo_id,
        revision=info.revision,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    return Path(local_dir)


def list_models() -> dict[str, ModelInfo]:
    """Return the registry of known models."""
    return dict(MODELS)
