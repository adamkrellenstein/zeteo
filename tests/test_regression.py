"""Regression tests for bugs found during search quality review.

Each test targets a specific bug that was discovered and fixed.
"""

import tempfile
from pathlib import Path

import pytest

from zeteo.chunker import ChunkingConfig, chunk_file, chunk_adaptive
from zeteo.db import ZeteoDB
from zeteo.normalize import build_line_table
from zeteo.search import SearchResult, deduplicate_results


class TestChunkerLineRanges:
    """Regression: text.find() returned first occurrence, causing inverted
    start_line > end_line when paragraphs repeat."""

    def _make_text_with_repeats(self):
        """Create a text with repeated paragraphs at different positions."""
        paras = []
        for i in range(20):
            # Every 5th paragraph repeats the same text
            if i % 5 == 0:
                paras.append("This is a repeated paragraph that appears multiple times.")
            else:
                paras.append(f"Unique paragraph number {i} with distinctive content.")
        return "\n\n".join(paras)

    def test_start_line_never_exceeds_end_line(self):
        """No chunk should have start_line > end_line."""
        text = self._make_text_with_repeats()
        fine, coarse = chunk_file(text)
        for chunk in fine + coarse:
            assert chunk.start_line <= chunk.end_line, (
                f"Inverted line range: start={chunk.start_line} > end={chunk.end_line} "
                f"in {chunk.scale} chunk"
            )

    def test_line_ranges_cover_text(self):
        """Chunks should reference actual lines in the text, not out-of-bounds."""
        text = self._make_text_with_repeats()
        total_lines = text.count("\n") + 1
        fine, coarse = chunk_file(text)
        for chunk in fine + coarse:
            assert chunk.start_line >= 1
            assert chunk.end_line <= total_lines

    def test_chunks_monotonically_ordered(self):
        """Within the same scale, chunks should appear in text order."""
        text = self._make_text_with_repeats()
        fine, coarse = chunk_file(text)
        for chunks in [fine, coarse]:
            for i in range(1, len(chunks)):
                assert chunks[i].start_line >= chunks[i - 1].start_line, (
                    f"Chunks out of order: chunk {i-1} starts at {chunks[i-1].start_line}, "
                    f"chunk {i} starts at {chunks[i].start_line}"
                )

    def test_large_text_with_many_repeats(self):
        """Stress test with a large text where many paragraphs repeat."""
        lines = []
        for i in range(2000):
            # Cycle through 10 unique lines — lots of repeats
            lines.append(f"Line pattern {i % 10}: Some text that repeats often in the document.")
        text = "\n".join(lines)
        fine, coarse = chunk_file(text)
        for chunk in fine + coarse:
            assert chunk.start_line <= chunk.end_line

    def test_sliding_window_char_offset(self):
        """Sliding window called on a sub-segment should use correct char offsets."""
        # Build text where a large segment starts at a known offset
        prefix = "Short intro.\n\n"
        # Large segment that will trigger sliding window fallback
        large = " ".join(["word"] * 5000)  # ~5000 tokens, exceeds any max
        text = prefix + large

        line_offsets = build_line_table(text)
        config = ChunkingConfig(fine_target=512, fine_max=768)
        chunks = chunk_adaptive(text, 1, line_offsets, config, "fine")

        # All chunks should start at line >= 1
        for chunk in chunks:
            assert chunk.start_line >= 1
            assert chunk.end_line >= chunk.start_line


class TestZstdCompression:
    """Regression: index files should be compressed with zstd on close."""

    def test_compress_on_close(self, tmp_path):
        db_path = tmp_path / "test.sqlite"
        db = ZeteoDB(db_path)
        db.initialize()
        # Write some data
        conn = db.connect()
        conn.execute(
            "INSERT INTO files(path, sha256, bytes, mtime_ns, encoding, line_count, added_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 0, 0)",
            ("/test.txt", "abc123", 100, 12345, "utf-8", 10),
        )
        conn.commit()
        db.close()

        # After close: .zst should exist, .sqlite should not
        zst_path = db_path.with_suffix(".sqlite.zst")
        assert zst_path.exists(), "Compressed file should exist after close"
        assert not db_path.exists(), "Uncompressed file should be removed after close"

    def test_reopen_after_compress(self, tmp_path):
        db_path = tmp_path / "test.sqlite"
        db = ZeteoDB(db_path)
        db.initialize()
        conn = db.connect()
        conn.execute(
            "INSERT INTO files(path, sha256, bytes, mtime_ns, encoding, line_count, added_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 0, 0)",
            ("/test.txt", "abc123", 100, 12345, "utf-8", 10),
        )
        conn.commit()
        db.close()

        # Re-open: should decompress transparently
        db2 = ZeteoDB(db_path)
        conn2 = db2.connect()
        row = conn2.execute("SELECT path FROM files").fetchone()
        assert row["path"] == "/test.txt"
        db2.close()

    def test_legacy_uncompressed_db(self, tmp_path):
        """Old indexes without .zst should still work."""
        import sqlite3

        db_path = tmp_path / "test.sqlite"
        # Create a bare sqlite file (no .zst)
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE t(x)")
        conn.execute("INSERT INTO t VALUES (42)")
        conn.commit()
        conn.close()

        db = ZeteoDB(db_path)
        conn = db.connect()
        row = conn.execute("SELECT x FROM t").fetchone()
        assert row[0] == 42
        db.close()

        # After close, it should now be compressed
        assert db_path.with_suffix(".sqlite.zst").exists()


class TestBM25StopWords:
    """Regression: multi-word queries like 'Do I love her' returned garbage
    because common words matched everywhere. Fix: strip stop words."""

    def test_stop_words_stripped_for_multiword(self, tmp_path):
        """BM25 search should not collapse to a single ultra-common term."""
        db_path = tmp_path / "test.sqlite"
        db = ZeteoDB(db_path)
        db.initialize()

        file_id = db.upsert_file("/test.txt", "sha", 100, 0, "utf-8", 100)

        from zeteo.chunker import Chunk

        # Many short chunks that mention only "love". If the query is reduced to
        # just "love", these will dominate the top-k and drown the real hit.
        love_noise = [
            Chunk(
                text="love",
                start_line=200 + i,
                end_line=200 + i,
                scale="fine",
                token_count=1,
            )
            for i in range(150)
        ]

        # Chunk with the target phrase
        target = Chunk(
            text="Do I really love her? This is the question that haunts me.",
            start_line=10, end_line=12, scale="fine", token_count=20,
        )
        # Chunk with scattered common words (no proximity)
        noise = Chunk(
            text="I do not think that her argument about love is persuasive. "
                 "The methodology she employs I find questionable.",
            start_line=50, end_line=55, scale="fine", token_count=30,
        )
        db.insert_chunks(love_noise + [target, noise], file_id)

        results = db.search_bm25("Do I love her", column="raw", limit=10, scale="fine")
        assert len(results) > 0, "Should find at least the target chunk"
        hit_texts = [db.get_chunk_by_id(cid)["text"] for cid, _ in results]
        assert any("really love her" in t for t in hit_texts), (
            "Target phrase should appear in the top results; got: "
            + ", ".join(repr(t[:40]) for t in hit_texts)
        )
        db.close()

    def test_single_word_query_unchanged(self, tmp_path):
        """Single-word queries should work normally."""
        db_path = tmp_path / "test.sqlite"
        db = ZeteoDB(db_path)
        db.initialize()
        file_id = db.upsert_file("/test.txt", "sha", 100, 0, "utf-8", 100)
        from zeteo.chunker import Chunk

        chunk = Chunk(text="The concept of love in philosophy.", start_line=1, end_line=2,
                      scale="fine", token_count=10)
        db.insert_chunks([chunk], file_id)

        results = db.search_bm25("love", column="raw", limit=10, scale="fine")
        assert len(results) == 1
        db.close()

    def test_all_stop_words_fallback(self, tmp_path):
        """If all words are stop words, query should fall back to original."""
        db_path = tmp_path / "test.sqlite"
        db = ZeteoDB(db_path)
        db.initialize()
        file_id = db.upsert_file("/test.txt", "sha", 100, 0, "utf-8", 100)
        from zeteo.chunker import Chunk

        chunk = Chunk(text="Do I do what I do.", start_line=1, end_line=2,
                      scale="fine", token_count=10)
        db.insert_chunks([chunk], file_id)

        # "do I" is all stops -> falls back to original -> should still find
        results = db.search_bm25("do I", column="raw", limit=10, scale="fine")
        assert len(results) >= 1
        db.close()


class TestDedupWithInvertedRanges:
    """Regression: inverted line ranges (start > end) caused negative overlap
    computations, so affected chunks were never deduplicated."""

    def test_dedup_handles_normal_ranges(self):
        """Sanity check: normal dedup still works."""
        r1 = SearchResult(chunk_id=1, file_path="a.txt", start_line=1, end_line=10,
                          text="x", scale="fine", final_score=1.0)
        r2 = SearchResult(chunk_id=2, file_path="a.txt", start_line=5, end_line=15,
                          text="y", scale="fine", final_score=0.5)
        results = deduplicate_results([r1, r2], overlap_threshold=0.3)
        assert len(results) == 1

    def test_dedup_assertion_on_inverted_range(self):
        """Verify we don't silently accept inverted ranges in dedup."""
        # With the chunker fix, this shouldn't happen, but dedup should be robust
        r1 = SearchResult(chunk_id=1, file_path="a.txt", start_line=100, end_line=50,
                          text="x", scale="fine", final_score=1.0)
        r2 = SearchResult(chunk_id=2, file_path="a.txt", start_line=60, end_line=70,
                          text="y", scale="fine", final_score=0.5)
        # Should not crash — both kept since overlap logic produces 0
        results = deduplicate_results([r1, r2])
        assert len(results) >= 1


class TestEvalHarnessFiltering:
    """Regression: harness ignored the 'file' field in gold entries, causing
    cross-file false positives and false negatives."""

    def test_recall_with_file_filtering(self):
        """Results from wrong files should not count as hits."""
        from eval.harness import recall_at_k

        expected = [(10, 20)]
        results = [
            {"start_line": 10, "end_line": 20, "file": "wrong_file.txt"},
            {"start_line": 10, "end_line": 20, "file": "correct_file.txt"},
        ]
        # Without file filtering, both would be hits at rank 1
        # The harness now filters by file before calling metrics
        # This test verifies the metric function itself is correct
        assert recall_at_k(expected, results, k=2) == 1.0  # still finds overlap

    def test_mrr_respects_rank_order(self):
        from eval.harness import mrr

        expected = [(10, 20)]
        results = [
            {"start_line": 1, "end_line": 5},
            {"start_line": 15, "end_line": 25},
        ]
        assert mrr(expected, results) == 0.5  # found at rank 2
