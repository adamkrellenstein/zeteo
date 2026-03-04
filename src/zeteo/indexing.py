"""Index lifecycle helpers used by the CLI and evaluation tools.

This module centralizes:
- "is this index compatible with the current build/config?" checks, and
- the "build/rebuild/update + backfill" orchestration.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

from zeteo.chunker import ChunkingConfig
from zeteo.db import SCHEMA_VERSION
from zeteo.index import IndexManager

log = logging.getLogger(__name__)

Reporter = Callable[[str, bool], None]

_DEFAULT_DENSE_MODEL = "BAAI/bge-m3"


def expected_dense_model_id() -> str:
    mid = os.environ.get("ZETEO_DENSE_MODEL", _DEFAULT_DENSE_MODEL).strip()
    return mid or _DEFAULT_DENSE_MODEL


def _read_manifest(index_dir: Path) -> dict | None:
    path = index_dir / "manifest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _legacy_uncompressed_db(mgr: IndexManager) -> bool:
    db_path = mgr.db.db_path
    zst_path = db_path.with_suffix(".sqlite.zst")
    return db_path.exists() and not zst_path.exists()


def _legacy_fts_schema(mgr: IndexManager) -> bool:
    try:
        conn = mgr.db.connect()
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
        ).fetchone()
        if not row or not row["sql"]:
            return False
        sql = str(row["sql"])
        return (
            "content='chunks'" in sql
            or 'content="chunks"' in sql
            or "content=chunks" in sql
        )
    except Exception:
        return False


def index_issue(
    mgr: IndexManager,
    *,
    dense_model_id: str | None = None,
    chunking_config: ChunkingConfig | None = None,
    chunker: str | None = None,
    require_micro: bool = True,
) -> str | None:
    """Return an issue string if the index should be rebuilt; otherwise None."""
    if not mgr.index_dir.exists():
        return "missing"

    manifest = _read_manifest(mgr.index_dir)
    if manifest is None:
        return "missing manifest"

    if int(manifest.get("version", -1)) != int(SCHEMA_VERSION):
        return "version mismatch"

    if _legacy_uncompressed_db(mgr):
        return "legacy uncompressed DB"

    if _legacy_fts_schema(mgr):
        return "legacy FTS schema"

    if require_micro:
        try:
            if "micro" not in set(mgr.db.list_scales()):
                return "missing micro chunks"
        except Exception:
            return "missing micro chunks"

    if dense_model_id is not None:
        have = (manifest.get("embedding") or {}).get("dense_model")
        if have != dense_model_id:
            return "dense model mismatch"

    if chunker is not None:
        have = (manifest.get("chunking") or {}).get("chunker")
        if have != chunker:
            return "chunker mismatch"

    if chunking_config is not None:
        have = manifest.get("chunking") or {}
        expect = {
            "chunker": chunker or "adaptive",
            "micro_target": chunking_config.micro_target,
            "micro_overlap": chunking_config.micro_overlap,
            "fine_target": chunking_config.fine_target,
            "fine_min": chunking_config.fine_min,
            "fine_max": chunking_config.fine_max,
            "fine_overlap": chunking_config.fine_overlap,
            "coarse_target": chunking_config.coarse_target,
            "coarse_min": chunking_config.coarse_min,
            "coarse_max": chunking_config.coarse_max,
            "coarse_overlap": chunking_config.coarse_overlap,
            "chars_per_token": chunking_config.chars_per_token,
        }
        for key, value in expect.items():
            if have.get(key) != value:
                return f"chunking mismatch ({key})"

    return None


def build_index(
    mgr: IndexManager,
    *,
    embeddings: bool = True,
    embed_scales: Sequence[str] = ("micro",),
    progress_callback=None,
    reporter: Reporter | None = None,
) -> dict:
    """Build the index from scratch for mgr.target into mgr.index_dir."""
    result = mgr.ingest(progress_callback=progress_callback)

    from zeteo.search import populate_fts_folded

    folded = populate_fts_folded(mgr.db)

    embedded = 0
    if embeddings:
        try:
            from zeteo.embed import embed_missing_chunks

            embedded = embed_missing_chunks(mgr.db, scales=embed_scales)
        except (ImportError, Exception) as e:
            if reporter:
                reporter(f"  Embeddings skipped: {e}", True)

    return {
        **result,
        "folded_chunks": int(folded),
        "embedded_chunks": int(embedded),
    }


def ensure_index(
    target: Path,
    *,
    index_dir: Path | None = None,
    chunking_config: ChunkingConfig | None = None,
    chunker: str = "hybrid_atomic",
    embeddings: bool = True,
    embed_scales: Sequence[str] = ("micro",),
    require_micro: bool = True,
    allow_incremental: bool = True,
    reporter: Reporter | None = None,
    progress_callback=None,
) -> IndexManager:
    """Open an index for `target`, building/rebuilding/updating as needed."""
    cfg = chunking_config or ChunkingConfig()
    mgr = IndexManager(target, index_dir=index_dir, chunking_config=cfg, chunker=chunker)

    dense_mid = expected_dense_model_id() if embeddings else None
    issue = index_issue(
        mgr,
        dense_model_id=dense_mid,
        chunking_config=cfg,
        chunker=chunker,
        require_micro=require_micro,
    )

    if issue is not None:
        if reporter:
            if issue == "missing":
                reporter("No index found. Building index...", True)
            else:
                reporter(f"Index format is outdated ({issue}). Rebuilding...", True)

        mgr.db.close()
        shutil.rmtree(mgr.index_dir, ignore_errors=True)
        mgr = IndexManager(target, index_dir=index_dir, chunking_config=cfg, chunker=chunker)
        build_index(
            mgr,
            embeddings=embeddings,
            embed_scales=embed_scales,
            progress_callback=progress_callback,
            reporter=reporter,
        )
        return mgr

    if allow_incremental and mgr.is_stale():
        if reporter:
            reporter("Index is stale. Updating...", True)
        mgr.ingest_incremental(progress_callback=progress_callback)

        from zeteo.search import populate_fts_folded_missing

        folded = populate_fts_folded_missing(mgr.db)
        if folded and reporter:
            reporter(f"  Folded: +{folded} chunks", True)

        if embeddings:
            try:
                from zeteo.embed import embed_missing_chunks

                embedded = embed_missing_chunks(mgr.db, scales=embed_scales)
                if embedded and reporter:
                    reporter(f"  Embedded: +{embedded} chunks", True)
            except (ImportError, Exception) as e:
                if reporter:
                    reporter(f"  Embedding backfill unavailable: {e}", True)
                else:
                    log.debug("Embedding backfill unavailable: %s", e)
    else:
        # Even if the index is "current", it can still be missing derived columns
        # (e.g. created with embeddings disabled). Ensure both are populated.
        try:
            from zeteo.search import populate_fts_folded_missing

            folded = populate_fts_folded_missing(mgr.db)
            if folded and reporter:
                reporter(f"  Folded: +{folded} chunks", True)
        except Exception:
            pass

        if embeddings:
            try:
                from zeteo.embed import embed_missing_chunks

                embedded = embed_missing_chunks(mgr.db, scales=embed_scales)
                if embedded and reporter:
                    reporter(f"  Embedded: +{embedded} chunks", True)
            except (ImportError, Exception) as e:
                if reporter:
                    reporter(f"  Embedding backfill unavailable: {e}", True)
                else:
                    log.debug("Embedding backfill unavailable: %s", e)

    return mgr
