"""Tests for the ingestion pipeline: discovery, encoding, normalization, chunking, DB."""

import tempfile
from pathlib import Path

import pytest

from zeteo.chunker import ChunkingConfig, chunk_file_multiscale, assign_coarse_groups
from zeteo.db import ZeteoDB
from zeteo.discovery import discover_files, is_binary
from zeteo.encoding import decode_file
from zeteo.expansion import fold_diacritics, transliterate_greek, expand_query
from zeteo.index import IndexManager, index_dir_for
from zeteo.normalize import normalize_minimal, build_line_table, chars_to_lines, SpanMap


class TestDiscovery:
    def test_discover_single_file(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("hello world")
        assert discover_files(f) == [f]

    def test_discover_directory(self, tmp_path):
        (tmp_path / "a.txt").write_text("hello")
        (tmp_path / "b.md").write_text("world")
        (tmp_path / "c.bin").write_bytes(b"\x00\x01\x02")
        files = discover_files(tmp_path)
        names = {f.name for f in files}
        assert "a.txt" in names
        assert "b.md" in names
        assert "c.bin" not in names

    def test_skip_hidden(self, tmp_path):
        hidden = tmp_path / ".hidden"
        hidden.mkdir()
        (hidden / "secret.txt").write_text("nope")
        (tmp_path / "visible.txt").write_text("yes")
        files = discover_files(tmp_path)
        assert len(files) == 1
        assert files[0].name == "visible.txt"

    def test_zeteoignore(self, tmp_path):
        (tmp_path / "keep.txt").write_text("keep")
        (tmp_path / "skip.txt").write_text("skip")
        (tmp_path / ".zeteoignore").write_text("skip.txt\n")
        files = discover_files(tmp_path)
        assert len(files) == 1
        assert files[0].name == "keep.txt"

    def test_is_binary(self, tmp_path):
        text_file = tmp_path / "text.txt"
        text_file.write_text("hello")
        assert not is_binary(text_file)

        bin_file = tmp_path / "bin.dat"
        bin_file.write_bytes(b"\x00\x01\x02")
        assert is_binary(bin_file)


class TestEncoding:
    def test_utf8(self, tmp_path):
        f = tmp_path / "utf8.txt"
        f.write_text("héllo wörld", encoding="utf-8")
        text, enc = decode_file(f)
        assert enc == "utf-8"
        assert "héllo" in text

    def test_utf8_bom(self, tmp_path):
        f = tmp_path / "bom.txt"
        f.write_bytes(b"\xef\xbb\xbfhello")
        text, enc = decode_file(f)
        assert text == "hello"
        assert enc == "utf-8"


class TestNormalization:
    def test_minimal_basic(self):
        text = "Hello  world\n\nSecond paragraph"
        norm, span_map = normalize_minimal(text)
        assert "Hello world" in norm
        assert "Second paragraph" in norm
        assert len(span_map) > 0

    def test_nfc_normalization(self):
        import unicodedata
        # NFD Greek text
        nfd = unicodedata.normalize("NFD", "φύσις")
        norm, _ = normalize_minimal(nfd)
        # Should be NFC
        assert norm == unicodedata.normalize("NFC", "φύσις")

    def test_control_char_removal(self):
        text = "hello\x00\x01world"
        norm, _ = normalize_minimal(text)
        assert "helloworld" in norm

    def test_span_map_lookup(self):
        text = "Line one\nLine two\nLine three"
        norm, span_map = normalize_minimal(text)
        # The span map should cover the whole text
        sl, el = span_map.lookup(0, 8)
        assert sl == 1
        assert el == 1

    def test_build_line_table(self):
        text = "line1\nline2\nline3"
        offsets = build_line_table(text)
        assert offsets == [0, 6, 12]

    def test_chars_to_lines(self):
        text = "line1\nline2\nline3"
        offsets = build_line_table(text)
        assert chars_to_lines(0, 5, offsets) == (1, 1)
        assert chars_to_lines(6, 11, offsets) == (2, 2)
        assert chars_to_lines(0, 17, offsets) == (1, 3)


class TestChunking:
    def test_chunk_file_basic(self):
        text = "\n\n".join([f"Paragraph {i}. " * 20 for i in range(20)])
        _, fine, coarse = chunk_file_multiscale(text)
        assert len(fine) > 0
        assert len(coarse) > 0
        assert all(c.scale == "fine" for c in fine)
        assert all(c.scale == "coarse" for c in coarse)

    def test_coarse_group_assignment(self):
        text = "\n\n".join([f"Paragraph {i}. " * 20 for i in range(20)])
        _, fine, coarse = chunk_file_multiscale(text)
        for fc in fine:
            assert fc.coarse_group_id is not None

    def test_chunk_preserves_text(self):
        text = "Short text that should be one chunk."
        _, fine, coarse = chunk_file_multiscale(text)
        assert len(fine) >= 1
        assert fine[0].text.strip() == text.strip()

    def test_citation_round_trip(self):
        lines = [f"Line {i}: some content here." for i in range(1, 101)]
        text = "\n".join(lines)
        _, fine, _ = chunk_file_multiscale(text)
        for chunk in fine:
            # Verify line numbers are within bounds
            assert 1 <= chunk.start_line <= 100
            assert 1 <= chunk.end_line <= 100
            assert chunk.start_line <= chunk.end_line
            # Verify we can extract original lines
            orig = "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
            assert len(orig) > 0


class TestExpansion:
    def test_fold_diacritics_greek(self):
        assert fold_diacritics("φύσις") == "φυσις"
        assert fold_diacritics("ψυχή") == "ψυχη"

    def test_fold_diacritics_latin(self):
        assert fold_diacritics("café") == "cafe"
        assert fold_diacritics("naïve") == "naive"

    def test_fold_diacritics_ligatures_and_sz(self):
        assert fold_diacritics("of\uFB01ce") == "office"  # ﬁ ligature
        assert fold_diacritics("groß") == "gross"  # ß -> ss
        assert fold_diacritics("ẞ") == "SS"  # uppercase sharp s

    def test_transliterate_greek(self):
        result = transliterate_greek("φύσις")
        assert result == "phusis"

    def test_transliterate_mixed(self):
        result = transliterate_greek("The word φύσις means nature")
        assert "phusis" in result
        assert "The word" in result

    def test_expand_query(self):
        expanded = expand_query("φύσις", ["folded", "translit"])
        assert "raw" in expanded
        assert "folded" in expanded
        assert "translit" in expanded
        assert expanded["raw"] == "φύσις"
        assert expanded["translit"] == "phusis"


class TestDatabase:
    def test_schema_creation(self, tmp_path):
        db = ZeteoDB(tmp_path / "test.sqlite")
        db.initialize()
        stats = db.stats()
        assert stats["files"] == 0
        assert stats["chunks"] == 0
        db.close()

    def test_file_upsert(self, tmp_path):
        db = ZeteoDB(tmp_path / "test.sqlite")
        db.initialize()
        fid = db.upsert_file("test.txt", "abc123", 100, 12345, "utf-8", 10)
        assert fid > 0
        rec = db.get_file("test.txt")
        assert rec is not None
        assert rec.sha256 == "abc123"
        db.close()

    def test_chunk_insert_and_query(self, tmp_path):
        from zeteo.chunker import Chunk
        db = ZeteoDB(tmp_path / "test.sqlite")
        db.initialize()
        fid = db.upsert_file("test.txt", "abc", 100, 12345, "utf-8", 10)
        chunks = [
            Chunk(text="hello world", start_line=1, end_line=5, scale="fine",
                  coarse_group_id=0, token_count=3),
            Chunk(text="hello world again", start_line=1, end_line=10, scale="coarse",
                  coarse_group_id=0, token_count=4),
        ]
        ids = db.insert_chunks(chunks, fid)
        assert len(ids) == 2
        stats = db.stats()
        assert stats["fine_chunks"] == 1
        assert stats["coarse_chunks"] == 1
        db.close()

    def test_bm25_search(self, tmp_path):
        from zeteo.chunker import Chunk
        db = ZeteoDB(tmp_path / "test.sqlite")
        db.initialize()
        fid = db.upsert_file("test.txt", "abc", 100, 12345, "utf-8", 10)
        chunks = [
            Chunk(text="The quick brown fox jumps over the lazy dog",
                  start_line=1, end_line=1, scale="fine", coarse_group_id=0, token_count=9),
            Chunk(text="A completely unrelated sentence about quantum physics",
                  start_line=2, end_line=2, scale="fine", coarse_group_id=0, token_count=7),
        ]
        db.insert_chunks(chunks, fid)
        results = db.search_bm25("fox", column="raw")
        assert len(results) > 0
        assert results[0][0] == 1  # first chunk should match
        db.close()


class TestIndexManager:
    def test_index_dir_for_file(self):
        p = index_dir_for(Path("/some/dir/notes.txt"))
        assert p == Path("/some/dir/.notes.txt.zeteo")

    def test_index_dir_for_dir(self):
        p = index_dir_for(Path("/some/dir/corpus"))
        assert p == Path("/some/dir/.corpus.zeteo")

    def test_full_ingest(self, tmp_path):
        # Create test files
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "file1.txt").write_text("First paragraph.\n\nSecond paragraph.\n\nThird paragraph.")
        (corpus / "file2.txt").write_text("Another file with some content.\n\nMore content here.")

        mgr = IndexManager(corpus)
        result = mgr.ingest()

        assert result["files"] == 2
        assert result["fine_chunks"] > 0
        assert result["coarse_chunks"] > 0
        assert len(result["errors"]) == 0

        stats = mgr.db.stats()
        assert stats["files"] == 2
        mgr.db.close()

    def test_incremental_skip_unchanged(self, tmp_path):
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "file1.txt").write_text("Some content here.")

        mgr = IndexManager(corpus)
        mgr.ingest()

        # Second run should skip
        result = mgr.ingest_incremental()
        assert result["skipped"] == 1
        assert result["processed"] == 0
        mgr.db.close()
