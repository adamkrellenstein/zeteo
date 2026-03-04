"""Dense (semantic) and token-level (LI/ColBERT-style) embedding helpers.

By default this uses BGE-M3 via sentence-transformers, but the dense model can be
overridden with `ZETEO_DENSE_MODEL` for evaluation and experiments.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
import sys

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from zeteo.db import ZeteoDB

log = logging.getLogger(__name__)

_DEFAULT_DENSE_MODEL = "BAAI/bge-m3"
_models: dict[str, SentenceTransformer] = {}

# Common plaintext noise patterns that harm semantic embeddings.
_PAGE_MARKER_RE = re.compile(
    r"^\s*Page(?:\s+Break)?\s+[0-9ivxlcdm]+(?:\s+Page(?:\s+Break)?\s+[0-9ivxlcdm]+)?\s*$",
    re.IGNORECASE,
)


def clean_for_embedding(text: str) -> str:
    """Remove boilerplate lines that are semantically meaningless.

    We keep line numbers for citation, but strip these from the *embedding text*
    so dense retrieval isn't distracted by repeated page markers.
    """
    kept: list[str] = []
    for line in text.split("\n"):
        if _PAGE_MARKER_RE.match(line):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def dense_model_id() -> str:
    """Return the dense embedding model id.

    Override with `ZETEO_DENSE_MODEL` (primarily for eval sweeps).
    """
    mid = os.environ.get("ZETEO_DENSE_MODEL", _DEFAULT_DENSE_MODEL).strip()
    return mid or _DEFAULT_DENSE_MODEL


def dense_max_seq_length() -> int | None:
    """Optional override for the model's max_seq_length (`ZETEO_DENSE_MAX_SEQ_LEN`)."""
    raw = os.environ.get("ZETEO_DENSE_MAX_SEQ_LEN")
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _get_model() -> SentenceTransformer:
    """Lazy-load and cache the configured dense model."""
    model_id = dense_model_id()
    model = _models.get(model_id)
    if model is not None:
        return model

    log.info("Loading dense model: %s", model_id)
    # Suppress progress bars during model load unless verbose.
    quiet = not log.isEnabledFor(logging.DEBUG)
    if quiet:
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

    model = SentenceTransformer(model_id)

    # Use a sensible max length for BGE-M3; allow overrides for experiments.
    max_len = dense_max_seq_length()
    if max_len is None and model_id == _DEFAULT_DENSE_MODEL:
        max_len = 512
    if max_len is not None:
        model.max_seq_length = max_len

    _models[model_id] = model
    log.info(
        "Dense model loaded (id=%s, dim=%d, max_seq=%d).",
        model_id,
        model.get_sentence_embedding_dimension(),
        model.max_seq_length,
    )
    return model


def get_query_embedding(query: str) -> np.ndarray:
    """Encode a query to a dense L2-normalized embedding."""
    model = _get_model()
    vec = model.encode(query, normalize_embeddings=True)
    return np.asarray(vec, dtype=np.float32)


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Encode texts to dense L2-normalized embeddings. Returns (N, dim) float32."""
    model = _get_model()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 100,
    )
    return np.asarray(vecs, dtype=np.float32)


def embed_all_chunks(db: ZeteoDB, batch_size: int = 32) -> int:
    """Generate and store embeddings for all chunks without embeddings.

    Returns number of chunks embedded.
    """
    conn = db.connect()
    return embed_missing_chunks(db, batch_size=batch_size)


def embed_missing_chunks(
    db: ZeteoDB,
    batch_size: int = 32,
    scales: Sequence[str] | None = None,
) -> int:
    """Generate and store embeddings for chunks missing embeddings.

    Scales:
      - None: embed all chunk scales.
      - Otherwise: embed only chunks whose scale is in the provided list.

    Returns number of chunks embedded.
    """
    conn = db.connect()

    where = "embedding IS NULL"
    params: list[object] = []
    if scales:
        placeholders = ",".join("?" for _ in scales)
        where += f" AND scale IN ({placeholders})"
        params.extend(scales)

    missing = conn.execute(f"SELECT COUNT(*) FROM chunks WHERE {where}", params).fetchone()[0]
    if not missing:
        return 0

    cursor = conn.execute(
        f"SELECT chunk_id, text FROM chunks WHERE {where} ORDER BY chunk_id",
        params,
    )

    log.info("Embedding %d chunks%s...", missing, f" (scales={','.join(scales)})" if scales else "")

    try:
        from tqdm import tqdm

        pbar = tqdm(total=missing, desc="Batches", unit="chunk", disable=not sys.stderr.isatty())
    except Exception:
        pbar = None

    total = 0
    while True:
        rows = cursor.fetchmany(batch_size)
        if not rows:
            break
        chunk_ids = [r["chunk_id"] for r in rows]
        texts = []
        for r in rows:
            raw = r["text"]
            cleaned = clean_for_embedding(raw)
            texts.append(cleaned if cleaned else raw)
        embeddings = embed_texts(texts, batch_size=batch_size)
        db.store_embeddings_batch(chunk_ids, embeddings)
        total += len(chunk_ids)
        if pbar:
            pbar.update(len(chunk_ids))

    if pbar:
        pbar.close()

    return total


def get_colbert_vecs(texts: list[str]) -> list[np.ndarray]:
    """Encode texts to per-token ColBERT vectors using BGE-M3's underlying model.

    Returns list of (num_tokens, dim) arrays — one per input text.
    Uses the model's last hidden state (before pooling) as token-level representations.
    """
    model = _get_model()
    tokenizer = model.tokenizer

    # Tokenize
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
        return_attention_mask=True,
    )

    device = model.device
    encoded = {k: v.to(device) for k, v in encoded.items()}

    # Get token-level representations from the transformer
    with torch.no_grad():
        outputs = model[0].auto_model(**encoded)
        # last_hidden_state: (batch, seq_len, hidden_dim)
        token_embeddings = outputs.last_hidden_state

    result = []
    for i in range(len(texts)):
        mask = encoded["attention_mask"][i]
        # Only keep non-padding tokens (skip CLS at 0 and SEP)
        seq_len = int(mask.sum().item())
        vecs = token_embeddings[i, 1 : seq_len - 1].cpu().numpy().astype(np.float32)
        # L2-normalize each token vector
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        vecs = vecs / norms
        result.append(vecs)

    return result
