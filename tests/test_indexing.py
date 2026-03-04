"""Tests for index lifecycle helpers (format checks + rebuild triggers)."""

from __future__ import annotations

import json
from pathlib import Path

from zeteo.db import SCHEMA_VERSION
from zeteo.indexing import index_issue


class _StubDB:
    def __init__(self, db_path: Path, scales: list[str] | None = None) -> None:
        self.db_path = db_path
        self._scales = scales or ["micro", "fine", "coarse"]

    def list_scales(self) -> list[str]:
        return list(self._scales)

    def connect(self):  # pragma: no cover - index_issue tolerates connect failures
        raise RuntimeError("stub")


class _StubMgr:
    def __init__(self, index_dir: Path, db: _StubDB) -> None:
        self.index_dir = index_dir
        self.db = db


def _write_manifest(index_dir: Path, *, version: int = SCHEMA_VERSION) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "manifest.json").write_text(json.dumps({"version": version}))


def test_index_issue_missing_index_dir(tmp_path):
    idx = tmp_path / ".missing.zeteo"
    mgr = _StubMgr(idx, _StubDB(idx / "index.sqlite"))
    assert index_issue(mgr) == "missing"


def test_index_issue_version_mismatch(tmp_path):
    idx = tmp_path / ".idx.zeteo"
    _write_manifest(idx, version=SCHEMA_VERSION - 1)
    mgr = _StubMgr(idx, _StubDB(idx / "index.sqlite"))
    assert index_issue(mgr) == "version mismatch"


def test_index_issue_missing_micro_chunks(tmp_path):
    idx = tmp_path / ".idx.zeteo"
    _write_manifest(idx)
    mgr = _StubMgr(idx, _StubDB(idx / "index.sqlite", scales=["fine", "coarse"]))
    assert index_issue(mgr, require_micro=True) == "missing micro chunks"


def test_index_issue_micro_ok(tmp_path):
    idx = tmp_path / ".idx.zeteo"
    _write_manifest(idx)
    mgr = _StubMgr(idx, _StubDB(idx / "index.sqlite", scales=["micro", "fine", "coarse"]))
    assert index_issue(mgr, require_micro=True) is None


def test_index_issue_legacy_uncompressed_db(tmp_path):
    idx = tmp_path / ".idx.zeteo"
    _write_manifest(idx)
    db_path = idx / "index.sqlite"
    db_path.write_bytes(b"not sqlite")
    mgr = _StubMgr(idx, _StubDB(db_path))
    assert index_issue(mgr) == "legacy uncompressed DB"

