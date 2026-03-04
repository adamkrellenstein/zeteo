"""SQLite database: schema, indexing, and querying.

Single source of truth for files, chunks, embeddings (as BLOBs), and FTS5.
On-disk storage uses zstd compression (~50% size reduction).
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zstandard as zstd

from zeteo.chunker import Chunk

log = logging.getLogger(__name__)

ZSTD_LEVEL = 3  # fast compression, ~50% ratio

_STOP_WORDS = frozenset(
    "a an and are as at be but by do does for from had has have he her "
    "him his how i if in into is it its me my no nor not of on or our s she so "
    "that the their them then there these they this to was we were what when "
    "which who will with would you your".split()
)

_SOFT_STOP_WORDS = frozenset(
    # Personal/possessive pronouns + negation often add specificity for short queries.
    "me you him her them us my your his their our no nor not".split()
)

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _strip_stops(query: str) -> str:
    """Remove stop words from a query for BM25, keeping content words only.

    Falls back to the original query if all words are stop words.
    """
    words = _WORD_RE.findall(query)
    if not words:
        return query

    content = [w for w in words if w.lower() not in _STOP_WORDS]
    if not content:
        return " ".join(words)

    # If stripping collapses the query to a single term, try to retain one
    # "soft" stop-word neighbor (e.g. "love her", "not good") for specificity.
    if len(content) == 1 and len(words) > 1:
        head = content[0]
        idx = next((i for i, w in enumerate(words) if w.lower() == head.lower()), -1)
        if idx >= 0:
            for j in range(idx + 1, len(words)):
                if words[j].lower() in _SOFT_STOP_WORDS:
                    return " ".join([head, words[j]])
            for j in range(idx - 1, -1, -1):
                if words[j].lower() in _SOFT_STOP_WORDS:
                    return " ".join([words[j], head])

    return " ".join(content)

# Index format version. Bump when on-disk layout or derived columns change
# in a way that requires a rebuild (zeteo does not support legacy indexes).
SCHEMA_VERSION = 2

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS files (
    file_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    path       TEXT NOT NULL UNIQUE,
    sha256     TEXT NOT NULL,
    bytes      INTEGER NOT NULL,
    mtime_ns   INTEGER NOT NULL,
    encoding   TEXT NOT NULL DEFAULT 'utf-8',
    line_count INTEGER NOT NULL DEFAULT 0,
    added_at   REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id         INTEGER NOT NULL REFERENCES files(file_id) ON DELETE CASCADE,
    scale           TEXT NOT NULL CHECK (scale IN ('micro', 'fine', 'coarse')),
    coarse_group_id INTEGER,
    start_line      INTEGER NOT NULL,
    end_line        INTEGER NOT NULL,
    text            TEXT NOT NULL,
    text_len        INTEGER NOT NULL,
    token_count     INTEGER NOT NULL DEFAULT 0,
    embedding       BLOB,
    created_at      REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_id);
CREATE INDEX IF NOT EXISTS idx_chunks_scale ON chunks(scale);
CREATE INDEX IF NOT EXISTS idx_chunks_coarse_group ON chunks(coarse_group_id);
"""

# FTS5 table: multi-column with raw and folded text
_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    raw,
    folded,
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, raw, folded) VALUES (new.chunk_id, new.text, '');
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    DELETE FROM chunks_fts WHERE rowid = old.chunk_id;
END;
"""


@dataclass
class FileRecord:
    file_id: int
    path: str
    sha256: str
    bytes: int
    mtime_ns: int
    encoding: str
    line_count: int


class ZeteoDB:
    """Interface to the zeteo SQLite index database.

    On-disk format is zstd-compressed (.sqlite.zst).  On open the file is
    decompressed to a working .sqlite; on close it is recompressed and the
    uncompressed file is removed.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._zst_path = db_path.with_suffix(".sqlite.zst")
        self._conn: sqlite3.Connection | None = None
        self._dirty = False

    def _decompress(self) -> None:
        """Decompress .zst to .sqlite for use."""
        dctx = zstd.ZstdDecompressor()
        with open(self._zst_path, "rb") as fin, open(self.db_path, "wb") as fout:
            dctx.copy_stream(fin, fout)
        log.debug("Decompressed %s -> %s", self._zst_path, self.db_path)

    def _compress(self) -> None:
        """Compress .sqlite to .zst and remove the uncompressed file."""
        cctx = zstd.ZstdCompressor(level=ZSTD_LEVEL)
        tmp = self._zst_path.with_suffix(".zst.tmp")
        with open(self.db_path, "rb") as fin, open(tmp, "wb") as fout:
            cctx.copy_stream(fin, fout)
        tmp.rename(self._zst_path)
        self.db_path.unlink(missing_ok=True)
        log.debug("Compressed %s -> %s", self.db_path, self._zst_path)

    def connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Decompress if only .zst exists.
        if self._zst_path.exists() and not self.db_path.exists():
            self._decompress()
        elif self.db_path.exists() and not self._zst_path.exists():
            raise RuntimeError(
                "Legacy uncompressed index DB is not supported. Rebuild the index."
            )
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        return self._conn

    def initialize(self) -> None:
        """Create schema if it doesn't exist."""
        conn = self.connect()
        conn.executescript(_SCHEMA)
        conn.executescript(_FTS_SCHEMA)
        conn.execute(
            "INSERT OR REPLACE INTO settings(key, value) VALUES (?, ?)",
            ("schema_version", str(SCHEMA_VERSION)),
        )
        conn.commit()
        self._dirty = True

    def close(self) -> None:
        if self._conn:
            # Checkpoint WAL so all data is in the main file before compressing
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError:
                pass
            self._conn.close()
            self._conn = None
        # Compress to .zst and clean up WAL/SHM files
        if self.db_path.exists():
            self._compress()
            for suffix in ("-wal", "-shm"):
                p = Path(str(self.db_path) + suffix)
                p.unlink(missing_ok=True)

    # --- File operations ---

    def upsert_file(
        self,
        path: str,
        sha256: str,
        size: int,
        mtime_ns: int,
        encoding: str,
        line_count: int,
    ) -> int:
        """Insert or update a file record. Returns file_id."""
        conn = self.connect()
        now = time.time()
        cursor = conn.execute(
            """INSERT INTO files(path, sha256, bytes, mtime_ns, encoding, line_count, added_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(path) DO UPDATE SET
                   sha256=excluded.sha256,
                   bytes=excluded.bytes,
                   mtime_ns=excluded.mtime_ns,
                   encoding=excluded.encoding,
                   line_count=excluded.line_count,
                   updated_at=excluded.updated_at""",
            (path, sha256, size, mtime_ns, encoding, line_count, now, now),
        )
        conn.commit()
        row = conn.execute("SELECT file_id FROM files WHERE path=?", (path,)).fetchone()
        return row["file_id"]

    def get_file(self, path: str) -> FileRecord | None:
        """Get a file record by path."""
        conn = self.connect()
        row = conn.execute("SELECT * FROM files WHERE path=?", (path,)).fetchone()
        if row is None:
            return None
        return FileRecord(
            file_id=row["file_id"],
            path=row["path"],
            sha256=row["sha256"],
            bytes=row["bytes"],
            mtime_ns=row["mtime_ns"],
            encoding=row["encoding"],
            line_count=row["line_count"],
        )

    def get_file_by_id(self, file_id: int) -> FileRecord | None:
        conn = self.connect()
        row = conn.execute("SELECT * FROM files WHERE file_id=?", (file_id,)).fetchone()
        if row is None:
            return None
        return FileRecord(
            file_id=row["file_id"],
            path=row["path"],
            sha256=row["sha256"],
            bytes=row["bytes"],
            mtime_ns=row["mtime_ns"],
            encoding=row["encoding"],
            line_count=row["line_count"],
        )

    def delete_file(self, file_id: int) -> None:
        """Delete a file and all its chunks."""
        conn = self.connect()
        conn.execute("DELETE FROM files WHERE file_id=?", (file_id,))
        conn.commit()

    def list_files(self) -> list[FileRecord]:
        conn = self.connect()
        rows = conn.execute("SELECT * FROM files ORDER BY path").fetchall()
        return [
            FileRecord(
                file_id=r["file_id"], path=r["path"], sha256=r["sha256"],
                bytes=r["bytes"], mtime_ns=r["mtime_ns"], encoding=r["encoding"],
                line_count=r["line_count"],
            )
            for r in rows
        ]

    # --- Chunk operations ---

    def insert_chunks(self, chunks: list[Chunk], file_id: int) -> list[int]:
        """Insert chunks for a file. Returns list of chunk_ids."""
        conn = self.connect()
        now = time.time()
        ids = []
        for chunk in chunks:
            cursor = conn.execute(
                """INSERT INTO chunks(file_id, scale, coarse_group_id, start_line, end_line,
                                     text, text_len, token_count, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    file_id, chunk.scale, chunk.coarse_group_id,
                    chunk.start_line, chunk.end_line,
                    chunk.text, len(chunk.text), chunk.token_count, now,
                ),
            )
            ids.append(cursor.lastrowid)
        conn.commit()
        return ids

    def delete_chunks_for_file(self, file_id: int) -> int:
        """Delete all chunks for a file. Returns count deleted."""
        conn = self.connect()
        cursor = conn.execute("DELETE FROM chunks WHERE file_id=?", (file_id,))
        conn.commit()
        return cursor.rowcount

    def get_chunks(
        self,
        scale: str | None = None,
        file_id: int | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        """Retrieve chunks, optionally filtered by scale and file."""
        conn = self.connect()
        query = "SELECT * FROM chunks WHERE 1=1"
        params: list = []
        if scale:
            query += " AND scale=?"
            params.append(scale)
        if file_id is not None:
            query += " AND file_id=?"
            params.append(file_id)
        query += " ORDER BY chunk_id"
        if limit:
            query += " LIMIT ?"
            params.append(limit)
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_chunk_by_id(self, chunk_id: int) -> dict | None:
        conn = self.connect()
        row = conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return dict(row) if row else None

    def list_scales(self) -> list[str]:
        """Return scales currently present in the chunks table."""
        conn = self.connect()
        rows = conn.execute("SELECT DISTINCT scale FROM chunks ORDER BY scale").fetchall()
        return [r["scale"] for r in rows]

    # --- Embedding operations ---

    def store_embedding(self, chunk_id: int, embedding: np.ndarray) -> None:
        """Store a dense embedding as a BLOB."""
        conn = self.connect()
        blob = embedding.astype(np.float16).tobytes()
        conn.execute("UPDATE chunks SET embedding=? WHERE chunk_id=?", (blob, chunk_id))
        conn.commit()

    def store_embeddings_batch(self, chunk_ids: list[int], embeddings: np.ndarray) -> None:
        """Store embeddings for multiple chunks."""
        conn = self.connect()
        for i, cid in enumerate(chunk_ids):
            blob = embeddings[i].astype(np.float16).tobytes()
            conn.execute("UPDATE chunks SET embedding=? WHERE chunk_id=?", (blob, cid))
        conn.commit()

    def load_embeddings(self, scale: str | None = None) -> tuple[list[int], np.ndarray]:
        """Load all embeddings into memory. Returns (chunk_ids, embedding_matrix)."""
        conn = self.connect()
        query = "SELECT chunk_id, embedding FROM chunks WHERE embedding IS NOT NULL"
        params: list = []
        if scale:
            query += " AND scale=?"
            params.append(scale)
        query += " ORDER BY chunk_id"
        rows = conn.execute(query, params).fetchall()

        if not rows:
            return [], np.array([], dtype=np.float32)

        chunk_ids = []
        vectors = []
        for row in rows:
            chunk_ids.append(row["chunk_id"])
            vec = np.frombuffer(row["embedding"], dtype=np.float16).astype(np.float32)
            vectors.append(vec)

        return chunk_ids, np.stack(vectors)

    # --- FTS operations ---

    def update_fts_folded(self, chunk_id: int, folded_text: str) -> None:
        """Update the folded text column in the FTS table."""
        conn = self.connect()
        conn.execute("UPDATE chunks_fts SET folded=? WHERE rowid=?", (folded_text, chunk_id))
        conn.commit()

    def search_bm25(
        self,
        query: str,
        column: str = "raw",
        limit: int = 100,
        scale: str | None = None,
        *,
        prefix: bool = False,
        prefix_min_len: int = 6,
        operator: str = "AND",
    ) -> list[tuple[int, float]]:
        """Search FTS5 index. Returns [(chunk_id, bm25_score), ...]."""
        conn = self.connect()
        if column not in ("raw", "folded"):
            raise ValueError(f"Invalid FTS column: {column}")
        if operator not in ("AND", "OR"):
            raise ValueError(f"Invalid operator: {operator!r}")

        # Strip stop words so common words don't dominate BM25 scoring.
        # "Do I love her" -> "love her" finds the passage accurately.
        stripped = _strip_stops(query)
        terms = _WORD_RE.findall(stripped)
        if not terms:
            return []
        if prefix:
            # SQLite FTS5 supports suffix '*' for prefix queries (e.g. Sprachspiel*).
            # Keep it conservative so we don't explode matches on short/common words.
            terms = [
                (t + "*" if len(t) >= prefix_min_len and not t.isdigit() else t)
                for t in terms
            ]
        joiner = " OR " if operator == "OR" else " "
        match_expr = joiner.join(f"{column}:{t}" for t in terms)
        base_query = """
            SELECT chunks_fts.rowid AS chunk_id, bm25(chunks_fts) AS score
            FROM chunks_fts
        """
        params: list = []

        if scale:
            base_query += """
                JOIN chunks ON chunks.chunk_id = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                AND chunks.scale = ?
                ORDER BY score
                LIMIT ?
            """
            params = [match_expr, scale, limit]
        else:
            base_query += """
                WHERE chunks_fts MATCH ?
                ORDER BY score
                LIMIT ?
            """
            params = [match_expr, limit]

        try:
            rows = conn.execute(base_query, params).fetchall()
            return [(r["chunk_id"], r["score"]) for r in rows]
        except sqlite3.OperationalError as e:
            log.warning("FTS5 query failed: %s", e)
            return []

    # --- Stats ---

    def stats(self) -> dict:
        """Get index statistics."""
        conn = self.connect()
        file_count = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        micro_count = conn.execute("SELECT COUNT(*) FROM chunks WHERE scale='micro'").fetchone()[0]
        fine_count = conn.execute("SELECT COUNT(*) FROM chunks WHERE scale='fine'").fetchone()[0]
        coarse_count = conn.execute("SELECT COUNT(*) FROM chunks WHERE scale='coarse'").fetchone()[0]
        embedded_count = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL"
        ).fetchone()[0]
        return {
            "files": file_count,
            "chunks": chunk_count,
            "micro_chunks": micro_count,
            "fine_chunks": fine_count,
            "coarse_chunks": coarse_count,
            "embedded_chunks": embedded_count,
        }
