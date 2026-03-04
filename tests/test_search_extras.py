"""Tests for search/index helpers that support multilingual + hybrid retrieval."""

from __future__ import annotations

import numpy as np
import pytest

from zeteo.db import ZeteoDB
from zeteo.search import (
    SearchResult,
    search_bm25,
    populate_fts_folded,
    populate_fts_folded_missing,
    reciprocal_rank_fusion,
)


def test_rrf_merges_component_scores():
    bm25 = SearchResult(
        chunk_id=1,
        file_path="a.txt",
        start_line=1,
        end_line=2,
        text="x",
        scale="micro",
        bm25_score=-5.0,
        final_score=-5.0,
    )
    dense = SearchResult(
        chunk_id=1,
        file_path="a.txt",
        start_line=1,
        end_line=2,
        text="x",
        scale="micro",
        dense_score=0.9,
        final_score=0.9,
    )

    fused = reciprocal_rank_fusion([bm25], [dense])
    assert len(fused) == 1
    r = fused[0]
    assert r.bm25_score == -5.0
    assert r.dense_score == 0.9
    assert r.rrf_score > 0


def test_populate_fts_folded_missing_only_updates_blanks(tmp_path):
    db = ZeteoDB(tmp_path / "test.sqlite")
    db.initialize()

    file_id = db.upsert_file("/test.txt", "sha", 100, 0, "utf-8", 1)
    from zeteo.chunker import Chunk

    chunk = Chunk(text="café", start_line=1, end_line=1, scale="micro", token_count=1)
    [chunk_id] = db.insert_chunks([chunk], file_id)

    conn = db.connect()
    before = conn.execute("SELECT folded FROM chunks_fts WHERE rowid=?", (chunk_id,)).fetchone()[0]
    assert before == ""

    updated = populate_fts_folded_missing(db)
    assert updated == 1

    after = conn.execute("SELECT folded FROM chunks_fts WHERE rowid=?", (chunk_id,)).fetchone()[0]
    assert after != ""
    assert "cafe" in after

    updated_again = populate_fts_folded_missing(db)
    assert updated_again == 0
    db.close()

def test_bm25_relaxes_to_or_when_and_empty(tmp_path):
    db = ZeteoDB(tmp_path / "test.sqlite")
    db.initialize()

    file_id = db.upsert_file("/test.txt", "sha", 100, 0, "utf-8", 1)
    from zeteo.chunker import Chunk

    chunks = [
        Chunk(text="Paul's Epistles", start_line=1, end_line=1, scale="micro", token_count=3),
        Chunk(text="a saint speaks", start_line=2, end_line=2, scale="micro", token_count=3),
    ]
    db.insert_chunks(chunks, file_id)
    populate_fts_folded(db)

    # No chunk contains both "saint" and "paul", so strict AND yields no results.
    # zeteo should relax to OR so the user still gets plausible matches.
    hits = search_bm25(db, "Saint Paul", strategies=["folded"], limit=10, scale="micro")
    assert hits
    assert any("Paul" in h.text for h in hits)
    db.close()


def test_embed_missing_chunks_respects_scales(tmp_path, monkeypatch):
    try:
        import zeteo.embed as embed
    except Exception as e:  # pragma: no cover
        pytest.skip(f"embed dependencies unavailable: {e}")

    # Patch out model usage.
    def _fake_embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
        return np.arange(len(texts) * 4, dtype=np.float32).reshape(len(texts), 4)

    monkeypatch.setattr(embed, "embed_texts", _fake_embed_texts)

    db = ZeteoDB(tmp_path / "test.sqlite")
    db.initialize()
    file_id = db.upsert_file("/test.txt", "sha", 100, 0, "utf-8", 1)

    from zeteo.chunker import Chunk

    chunks = [
        Chunk(text="a", start_line=1, end_line=1, scale="micro", token_count=1),
        Chunk(text="b", start_line=2, end_line=2, scale="micro", token_count=1),
        Chunk(text="c", start_line=3, end_line=3, scale="fine", token_count=1),
    ]
    db.insert_chunks(chunks, file_id)

    embedded = embed.embed_missing_chunks(db, batch_size=2, scales=("micro",))
    assert embedded == 2

    conn = db.connect()
    micro_emb = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE scale='micro' AND embedding IS NOT NULL"
    ).fetchone()[0]
    fine_emb = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE scale='fine' AND embedding IS NOT NULL"
    ).fetchone()[0]
    assert micro_emb == 2
    assert fine_emb == 0
    db.close()
