"""Index management: orchestrates ingestion, chunking, embedding, and storage."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

from zeteo import __version__
from zeteo.chunker import ChunkingConfig, chunk_file_multiscale
from zeteo.db import SCHEMA_VERSION, ZeteoDB
from zeteo.discovery import discover_files
from zeteo.encoding import decode_file
from zeteo.normalize import normalize_minimal

log = logging.getLogger(__name__)


def index_dir_for(target: Path) -> Path:
    """Compute the index directory path for a target.

    Convention: dir(P) / ("." + basename(P) + ".zeteo")
    """
    target = target.resolve()
    parent = target.parent
    name = "." + target.name + ".zeteo"
    return parent / name


class IndexManager:
    """Manages the full indexing pipeline for a target path."""

    def __init__(
        self,
        target: Path,
        index_dir: Path | None = None,
        chunking_config: ChunkingConfig | None = None,
        chunker: str = "hybrid_atomic",
    ) -> None:
        self.target = target.resolve()
        self.index_dir = index_dir or index_dir_for(self.target)
        self.config = chunking_config or ChunkingConfig()
        self.chunker = chunker
        self.db = ZeteoDB(self.index_dir / "index.sqlite")

    def initialize(self) -> None:
        """Create index directory and initialize database."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.db.initialize()
        self._write_manifest()

    def _write_manifest(self) -> None:
        dense_model = os.environ.get("ZETEO_DENSE_MODEL", "BAAI/bge-m3").strip() or "BAAI/bge-m3"
        manifest = {
            "version": SCHEMA_VERSION,
            "tool_version": __version__,
            "target": str(self.target),
            "embedding": {
                "dense_model": dense_model,
            },
            "chunking": {
                "chunker": self.chunker,
                "micro_target": self.config.micro_target,
                "micro_overlap": self.config.micro_overlap,
                "fine_target": self.config.fine_target,
                "fine_min": self.config.fine_min,
                "fine_max": self.config.fine_max,
                "fine_overlap": self.config.fine_overlap,
                "coarse_target": self.config.coarse_target,
                "coarse_min": self.config.coarse_min,
                "coarse_max": self.config.coarse_max,
                "coarse_overlap": self.config.coarse_overlap,
                "chars_per_token": self.config.chars_per_token,
            },
            "created_at": time.time(),
        }
        manifest_path = self.index_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))

    def ingest(self, progress_callback=None) -> dict:
        """Run full ingestion: discover files, chunk, and store.

        Returns stats dict.
        """
        self.initialize()

        files = discover_files(self.target)
        total_files = len(files)
        total_micro = 0
        total_fine = 0
        total_coarse = 0
        errors = []

        for i, fpath in enumerate(files):
            if progress_callback:
                progress_callback(i, total_files, fpath.name)
            try:
                self._ingest_file(fpath)
                stats = self.db.stats()
                total_micro = stats["micro_chunks"]
                total_fine = stats["fine_chunks"]
                total_coarse = stats["coarse_chunks"]
            except Exception as e:
                log.error("Failed to ingest %s: %s", fpath, e)
                errors.append((str(fpath), str(e)))

        return {
            "files": total_files,
            "micro_chunks": total_micro,
            "fine_chunks": total_fine,
            "coarse_chunks": total_coarse,
            "errors": errors,
        }

    def _ingest_file(self, fpath: Path) -> None:
        """Ingest a single file: decode, normalize, chunk, store."""
        # Compute file hash
        raw_bytes = fpath.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        stat = fpath.stat()
        mtime_ns = stat.st_mtime_ns

        # Check if file is unchanged
        existing = self.db.get_file(str(fpath))
        if existing and existing.sha256 == sha256:
            log.debug("Skipping unchanged file: %s", fpath)
            return

        # Decode
        text, encoding = decode_file(fpath)
        line_count = text.count("\n") + 1

        # Normalize
        normalized, span_map = normalize_minimal(text)

        # Upsert file record
        file_id = self.db.upsert_file(
            path=str(fpath),
            sha256=sha256,
            size=len(raw_bytes),
            mtime_ns=mtime_ns,
            encoding=encoding,
            line_count=line_count,
        )

        # Delete old chunks if re-indexing
        self.db.delete_chunks_for_file(file_id)

        # Chunk
        micro_chunks, fine_chunks, coarse_chunks = chunk_file_multiscale(
            normalized,
            self.config,
            chunker=self.chunker,
        )

        # Store chunks
        all_chunks = micro_chunks + fine_chunks + coarse_chunks
        for chunk in all_chunks:
            chunk.file_id = file_id
        self.db.insert_chunks(all_chunks, file_id)

    def ingest_incremental(self, progress_callback=None) -> dict:
        """Incremental re-index: only process changed/new files.

        Checks mtime first (fast), then sha256 (definitive).
        """
        self.initialize()

        files = discover_files(self.target)
        total = len(files)
        processed = 0
        skipped = 0
        removed = 0

        # Track which files still exist
        current_paths = {str(f) for f in files}

        # Remove files that no longer exist
        for frec in self.db.list_files():
            if frec.path not in current_paths:
                self.db.delete_file(frec.file_id)
                removed += 1

        for i, fpath in enumerate(files):
            if progress_callback:
                progress_callback(i, total, fpath.name)

            stat = fpath.stat()
            existing = self.db.get_file(str(fpath))

            if existing:
                # Fast path: check mtime
                if existing.mtime_ns == stat.st_mtime_ns:
                    skipped += 1
                    continue
                # Slow path: check sha256
                sha256 = hashlib.sha256(fpath.read_bytes()).hexdigest()
                if existing.sha256 == sha256:
                    # mtime changed but content didn't — update mtime
                    self.db.upsert_file(
                        path=str(fpath),
                        sha256=sha256,
                        size=existing.bytes,
                        mtime_ns=stat.st_mtime_ns,
                        encoding=existing.encoding,
                        line_count=existing.line_count,
                    )
                    skipped += 1
                    continue

            try:
                self._ingest_file(fpath)
                processed += 1
            except Exception as e:
                log.error("Failed to ingest %s: %s", fpath, e)

        return {
            "total_files": total,
            "processed": processed,
            "skipped": skipped,
            "removed": removed,
        }

    def is_stale(self) -> bool:
        """Check if any indexed files have changed."""
        for frec in self.db.list_files():
            fpath = Path(frec.path)
            if not fpath.exists():
                return True
            try:
                if fpath.stat().st_mtime_ns != frec.mtime_ns:
                    return True
            except OSError:
                return True
        return False
