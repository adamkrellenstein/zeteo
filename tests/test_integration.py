"""Integration tests: full index-and-search pipeline on synthetic corpus.

Tests the BM25 pipeline end-to-end without requiring BGE-M3.
"""

import json
import tempfile
from pathlib import Path

import pytest

from zeteo.db import ZeteoDB, _strip_stops
from zeteo.index import IndexManager
from zeteo.search import search_bm25, deduplicate_results


CORPUS_FILES = {
    "english.txt": """\
Chapter 1: The Beginning

The cat sat on the mat in the sunny afternoon.
It was a beautiful day in the small village.
The villagers were busy with their daily routines.

Chapter 2: The Question

Do I really love her, or am I only pretending to myself?
This question haunted him for many sleepless nights.
He could not find peace until he confronted the truth.

Chapter 3: Philosophy

The limits of my language mean the limits of my world.
What we cannot speak about we must pass over in silence.
The world is everything that is the case.
""",
    "german_mixed.txt": """\
Einleitung

Das Ding an sich kann nicht erkannt werden.
The thing in itself cannot be known through experience.
Kant argued this point extensively in his Critique.

Die Sprache und das Sprachspiel

Wittgenstein introduced the concept of Sprachspiel.
A language-game is a form of life, not merely a calculus.
Wenn ich bestimmte einfache Sprachspiele beschreibe.
""",
    "greek_text.txt": """\
Ancient Philosophy

The concept of φύσις (physis) was central to Greek thought.
Aristotle discussed φυσις in his Physics and Metaphysics.
The soul (ψυχή) was considered the form of the body.

Modern Interpretations

Heidegger returned to the question of φύσις in his lectures.
The pre-Socratics understood nature differently than we do.
""",
}


@pytest.fixture
def corpus_dir(tmp_path):
    """Create a temporary corpus directory with test files."""
    for name, content in CORPUS_FILES.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    return tmp_path


@pytest.fixture
def indexed_corpus(corpus_dir):
    """Build an index on the synthetic corpus (BM25 only, no embeddings)."""
    mgr = IndexManager(corpus_dir)
    mgr.ingest()

    from zeteo.search import populate_fts_folded
    populate_fts_folded(mgr.db)

    yield mgr
    mgr.db.close()


class TestBM25Pipeline:
    """End-to-end BM25 search on synthetic corpus."""

    def test_exact_phrase_match(self, indexed_corpus):
        """'the cat sat on the mat' should find the right chunk."""
        results = search_bm25(indexed_corpus.db, "the cat sat on the mat", limit=10, scale="fine")
        assert len(results) > 0
        top = results[0]
        assert "cat sat on the mat" in top.text
        assert "english.txt" in top.file_path

    def test_common_word_query_with_stop_removal(self, indexed_corpus):
        """'Do I love her' should find 'Do I really love her' via stop word stripping."""
        results = search_bm25(indexed_corpus.db, "Do I love her", limit=10, scale="fine")
        assert len(results) > 0
        top = results[0]
        assert "really love her" in top.text

    def test_german_term(self, indexed_corpus):
        """'Sprachspiel' should find the passage about language-games."""
        results = search_bm25(indexed_corpus.db, "Sprachspiel", limit=10, scale="fine")
        assert len(results) > 0
        found_texts = " ".join(r.text for r in results)
        assert "Sprachspiel" in found_texts

    def test_greek_diacritics_via_folded(self, indexed_corpus):
        """Folded search for φύσις should match φυσις."""
        results = search_bm25(
            indexed_corpus.db, "φύσις", strategies=["folded"], limit=10, scale="fine",
        )
        assert len(results) > 0
        found_texts = " ".join(r.text for r in results)
        assert "φύσις" in found_texts or "φυσις" in found_texts

    def test_cross_file_results(self, indexed_corpus):
        """A broad query should return results from multiple files."""
        results = search_bm25(indexed_corpus.db, "philosophy", limit=20, scale="fine")
        files = {Path(r.file_path).name for r in results}
        # "philosophy" appears in english.txt (Chapter 3) and greek_text.txt
        assert len(files) >= 2

    def test_line_range_sanity(self, indexed_corpus):
        """No result should have start_line > end_line."""
        for query in ["cat", "love", "Sprachspiel", "philosophy"]:
            results = search_bm25(indexed_corpus.db, query, limit=20)
            for r in results:
                assert r.start_line <= r.end_line, (
                    f"Inverted range for query '{query}': {r.start_line}-{r.end_line}"
                )


class TestStopWordStripping:
    """Unit tests for the _strip_stops function."""

    def test_strips_common_words(self):
        # Keep a "soft" stop word when stripping would collapse to a single term.
        assert _strip_stops("Do I love her") == "love her"

    def test_preserves_content_words(self):
        assert _strip_stops("transcendental aesthetic") == "transcendental aesthetic"

    def test_all_stops_falls_back(self):
        assert _strip_stops("do I") == "do I"

    def test_single_content_word(self):
        assert _strip_stops("love") == "love"

    def test_mixed_case(self):
        assert _strip_stops("The Cat Sat") == "Cat Sat"

    def test_empty_string(self):
        assert _strip_stops("") == ""


class TestEvalMetrics:
    """Test the eval harness metric functions."""

    def test_is_hit_full_overlap(self):
        from eval.harness import _is_hit
        assert _is_hit(10, 20, 10, 20) is True

    def test_is_hit_partial_sufficient(self):
        from eval.harness import _is_hit
        # Result covers lines 10-20, expected 15-20 (6 lines overlap out of 6 expected)
        assert _is_hit(10, 20, 15, 20) is True

    def test_is_hit_insufficient_overlap(self):
        from eval.harness import _is_hit
        # Partial overlap that covers <30% of the smaller range should miss.
        # r=10-20 (11 lines), exp=18-28 (11 lines), overlap=3/11=27%.
        assert _is_hit(10, 20, 18, 28) is False

    def test_is_hit_no_overlap(self):
        from eval.harness import _is_hit
        assert _is_hit(1, 5, 10, 20) is False

    def test_is_hit_coarse_chunk_rejected(self):
        from eval.harness import _is_hit
        # Coarse chunk 1-500, expected 10-15 (6 lines overlap, 6/6 = 100% of expected)
        # This SHOULD hit because the expected range is fully covered
        assert _is_hit(1, 500, 10, 15) is True

    def test_recall_with_tight_overlap(self):
        from eval.harness import recall_at_k
        expected = [(10, 20)]
        results = [
            {"start_line": 20, "end_line": 30},  # 1/11 overlap -> miss
            {"start_line": 12, "end_line": 22},  # 9/11 overlap -> hit
        ]
        assert recall_at_k(expected, results, k=2) == 1.0
        assert recall_at_k(expected, results, k=1) == 0.0  # first result is a miss
