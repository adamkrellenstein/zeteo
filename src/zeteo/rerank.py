"""Late-interaction (ColBERT-style) reranking.

Scores query tokens against passage tokens using MaxSim with optional
IDF weighting to downweight stop tokens.
"""

from __future__ import annotations

import logging
import math
from collections import Counter

import numpy as np

from zeteo.db import ZeteoDB
from zeteo.search import SearchResult

log = logging.getLogger(__name__)


def _compute_idf_weights(query_tokens: list[str], doc_freq: dict[str, int], num_docs: int) -> np.ndarray:
    """Compute IDF weights for query tokens.

    IDF = log((N - df + 0.5) / (df + 0.5) + 1) (BM25-style)
    """
    weights = []
    for token in query_tokens:
        df = doc_freq.get(token.lower(), 1)
        idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
        weights.append(max(idf, 0.1))  # floor to avoid zero weights
    return np.array(weights, dtype=np.float32)


def _maxsim_score(
    query_vecs: np.ndarray,
    doc_vecs: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Compute ColBERT MaxSim score.

    Score = Σ_i w_i * max_j cos(q_i, d_j)

    query_vecs: (num_query_tokens, dim)
    doc_vecs: (num_doc_tokens, dim)
    weights: (num_query_tokens,) optional IDF weights
    """
    if query_vecs.size == 0 or doc_vecs.size == 0:
        return 0.0

    # Normalize
    q_norm = np.linalg.norm(query_vecs, axis=1, keepdims=True)
    d_norm = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    q_norm = np.maximum(q_norm, 1e-8)
    d_norm = np.maximum(d_norm, 1e-8)
    query_vecs = query_vecs / q_norm
    doc_vecs = doc_vecs / d_norm

    # Similarity matrix: (num_q, num_d)
    sim_matrix = query_vecs @ doc_vecs.T
    # MaxSim: for each query token, take max similarity across doc tokens
    max_sims = sim_matrix.max(axis=1)

    if weights is not None:
        # Weight by IDF but normalize by number of tokens (not weight sum)
        # so the score reflects how much the high-IDF tokens match
        w = weights / (weights.mean() + 1e-8)  # mean-normalize: avg weight = 1
        return float((max_sims * w).mean())
    else:
        return float(max_sims.mean())


def _get_coarse_context(result: SearchResult, db: ZeteoDB, max_tokens: int = 512) -> str:
    """Get coarse context centered on the matched fine chunk.

    Uses the coarse_group_id to find the coarse chunk, then trims
    to max_tokens worth of characters.
    """
    if result.coarse_group_id is not None:
        conn = db.connect()
        row = conn.execute(
            """SELECT text FROM chunks
               WHERE file_id = (SELECT file_id FROM chunks WHERE chunk_id = ?)
               AND scale = 'coarse'
               AND coarse_group_id = ?
               LIMIT 1""",
            (result.chunk_id, result.coarse_group_id),
        ).fetchone()
        if row:
            text = row["text"]
            # Rough trim to max tokens (chars_per_token ~ 4)
            max_chars = max_tokens * 4
            if len(text) > max_chars:
                # Center on the fine chunk text
                fine_pos = text.find(result.text[:100])
                if fine_pos >= 0:
                    start = max(0, fine_pos - max_chars // 2)
                    text = text[start : start + max_chars]
                else:
                    text = text[:max_chars]
            return text

    # Fallback: use the chunk's own text
    return result.text


def rerank_late_interaction(
    candidates: list[SearchResult],
    query: str,
    db: ZeteoDB,
    use_idf: bool = True,
    context_max_tokens: int = 512,
) -> list[SearchResult]:
    """Rerank candidates using ColBERT-style late interaction.

    Encodes query and each candidate passage on-the-fly using BGE-M3
    ColBERT mode, then scores with MaxSim.
    """
    if not candidates:
        return candidates

    from zeteo.embed import get_colbert_vecs

    log.info("LI reranking %d candidates...", len(candidates))

    # Encode query
    query_vecs_list = get_colbert_vecs([query])
    if not query_vecs_list:
        return candidates
    query_vecs = query_vecs_list[0]

    # IDF weights: compute per-subword-token using the model tokenizer
    weights = None
    if use_idf:
        from zeteo.embed import _get_model

        model = _get_model()
        tokenizer = model.tokenizer
        encoded = tokenizer(query, add_special_tokens=True)
        # Skip CLS and SEP (get_colbert_vecs also strips them)
        token_ids = encoded["input_ids"][1:-1]
        subtokens = [tokenizer.decode([tid]).strip().lower() for tid in token_ids]

        # Document frequency: how many candidates contain each subtoken
        doc_freq: dict[str, int] = Counter()
        for r in candidates:
            doc_lower = r.text.lower()
            for st in set(subtokens):
                if st and st in doc_lower:
                    doc_freq[st] += 1
        weights = _compute_idf_weights(subtokens, dict(doc_freq), len(candidates))

        # Verify alignment with query_vecs (should match since both skip CLS/SEP)
        if len(weights) != query_vecs.shape[0]:
            log.debug(
                "IDF weight count (%d) != query_vecs count (%d), disabling IDF",
                len(weights), query_vecs.shape[0],
            )
            weights = None

    # Score each candidate
    for result in candidates:
        context = _get_coarse_context(result, db, max_tokens=context_max_tokens)
        doc_vecs_list = get_colbert_vecs([context])
        if doc_vecs_list:
            doc_vecs = doc_vecs_list[0]
            result.li_score = _maxsim_score(query_vecs, doc_vecs, weights)
            result.final_score = result.li_score
        else:
            result.li_score = 0.0

    # Sort by LI score descending
    candidates.sort(key=lambda r: r.li_score, reverse=True)
    return candidates
