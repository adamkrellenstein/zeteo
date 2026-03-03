"""Tests for CLI formatting, highlighting, and output."""

import re
import tempfile
from pathlib import Path

from zeteo.cli import (
    _has_micro_scale,
    _has_legacy_uncompressed_db,
    _build_highlight_re,
    _candidate_budget,
    _mode_defaults,
    _c,
    _format_result,
    _display_window,
    _cluster_overlapping_display_windows,
    _format_cluster_context,
    _get_context_lines,
    _highlight,
    _BOLD,
    _BOLD_RED,
    _DIM,
    _GREEN,
    _MAGENTA,
    _RESET,
)
from zeteo.search import SearchResult


def _make_result(**overrides):
    defaults = dict(
        chunk_id=1, file_path="/tmp/test.txt", start_line=5, end_line=9,
        text="some text", scale="fine",
    )
    defaults.update(overrides)
    return SearchResult(**defaults)


def _make_test_file(lines: list[str]) -> str:
    """Write lines to a temp file and return its path."""
    p = Path(tempfile.mktemp(suffix=".txt"))
    p.write_text("\n".join(lines))
    return str(p)


class TestAnsiHelpers:
    def test_color_enabled(self):
        assert _c("hello", _MAGENTA, True) == f"{_MAGENTA}hello{_RESET}"

    def test_color_disabled(self):
        assert _c("hello", _MAGENTA, False) == "hello"


class TestHighlightRegex:
    def test_simple_query(self):
        pat = _build_highlight_re("transcendental")
        assert pat is not None
        assert pat.search("the transcendental method")
        assert not pat.search("the empirical method")

    def test_multi_word(self):
        pat = _build_highlight_re("transcendental aesthetic")
        assert pat is not None
        assert pat.search("transcendental logic")
        assert pat.search("pure aesthetic")

    def test_case_insensitive(self):
        pat = _build_highlight_re("Reason")
        assert pat is not None
        assert pat.search("pure reason")
        assert pat.search("REASON")

    def test_diacritic_folding(self):
        pat = _build_highlight_re("φύσις")
        assert pat is not None
        # Should match folded form too
        assert pat.search("φυσις")
        assert pat.search("φύσις")

    def test_empty_query(self):
        assert _build_highlight_re("") is None
        assert _build_highlight_re("   ") is None

    def test_regex_special_chars_escaped(self):
        pat = _build_highlight_re("what?")
        assert pat is not None
        assert pat.search("what?")
        assert not pat.search("what!")  # ? should be literal, not regex

    def test_single_letter_word_boundary(self):
        pat = _build_highlight_re("I")
        assert pat is not None
        assert pat.search("Do I love her")
        assert not pat.search("introspection")


class TestRetrievalDefaults:
    def test_micro_scale_preferred(self):
        class _DB:
            @staticmethod
            def list_scales():
                return ["coarse", "fine", "micro"]

        class _Mgr:
            db = _DB()

        assert _has_micro_scale(_Mgr()) is True

    def test_old_index_without_micro(self):
        class _DB:
            @staticmethod
            def list_scales():
                return ["coarse", "fine"]

        class _Mgr:
            db = _DB()

        assert _has_micro_scale(_Mgr()) is False

    def test_legacy_uncompressed_db_detected(self, tmp_path):
        db_path = tmp_path / "index.sqlite"
        db_path.write_text("not real sqlite")

        class _DB:
            def __init__(self, path):
                self.db_path = path

        class _Mgr:
            def __init__(self, path):
                self.db = _DB(path)

        assert _has_legacy_uncompressed_db(_Mgr(db_path)) is True

    def test_compressed_db_not_legacy(self, tmp_path):
        db_path = tmp_path / "index.sqlite"
        db_path.with_suffix(".sqlite.zst").write_bytes(b"zst")

        class _DB:
            def __init__(self, path):
                self.db_path = path

        class _Mgr:
            def __init__(self, path):
                self.db = _DB(path)

        assert _has_legacy_uncompressed_db(_Mgr(db_path)) is False

    def test_short_query_expands_candidate_budget(self):
        assert _candidate_budget("Do I love her", 100) == 300
        assert _candidate_budget("long descriptive query with many terms here", 250) == 250

    def test_mode_defaults_fast(self):
        assert _mode_defaults("fast") == (False, True, True, 100)

    def test_mode_defaults_balanced(self):
        assert _mode_defaults("balanced") == (False, False, True, 200)

    def test_mode_defaults_deep(self):
        assert _mode_defaults("deep") == (False, False, False, 300)


class TestHighlightLine:
    def test_highlights_match(self):
        pat = _build_highlight_re("reason")
        result = _highlight("pure reason is good", pat, color=True)
        assert _BOLD_RED in result
        assert "reason" in result

    def test_no_color(self):
        pat = _build_highlight_re("reason")
        result = _highlight("pure reason is good", pat, color=False)
        assert _BOLD_RED not in result
        assert result == "pure reason is good"

    def test_no_pattern(self):
        result = _highlight("some text", None, color=True)
        assert result == "some text"

    def test_multiple_matches(self):
        pat = _build_highlight_re("the")
        result = _highlight("the cat and the dog", pat, color=True)
        assert result.count(_BOLD_RED) == 2


class TestGetContextLines:
    def test_small_chunk_full_display(self):
        lines = [f"line {i}" for i in range(20)]
        path = _make_test_file(lines)
        # Chunk lines 5-7 (1-indexed), context=2
        result = _get_context_lines(path, 5, 7, context=2)
        # Should show lines 3-9 (2 before, 3 chunk, 2 after)
        assert len(result) == 7
        # Lines 5-7 should be marked with >
        assert result[0].startswith(" ")  # line 3 = context
        assert result[1].startswith(" ")  # line 4 = context
        assert result[2].startswith(">")  # line 5 = match
        assert result[3].startswith(">")  # line 6 = match
        assert result[4].startswith(">")  # line 7 = match
        assert result[5].startswith(" ")  # line 8 = context
        assert result[6].startswith(" ")  # line 9 = context

    def test_large_chunk_truncated(self):
        lines = [f"line {i}" for i in range(500)]
        path = _make_test_file(lines)
        # Chunk spanning 200 lines, context=2 -> max_excerpt=5
        result = _get_context_lines(path, 100, 300, context=2)
        # Should show 2 context + 5 excerpt + ellipsis = 8 entries
        assert len(result) == 8
        assert "..." in result[-1]
        assert "196 more lines" in result[-1]

    def test_large_chunk_with_more_context(self):
        lines = [f"line {i}" for i in range(500)]
        path = _make_test_file(lines)
        # context=5 -> max_excerpt=11
        result = _get_context_lines(path, 100, 300, context=5)
        assert len(result) == 5 + 11 + 1  # 5 context + 11 excerpt + ellipsis
        assert "..." in result[-1]

    def test_form_feed_does_not_shift_line_numbers(self):
        path = _make_test_file(["first", "second\fpagebreak", "third"])
        # start_line=2 should still refer to the second '\n'-delimited line.
        result = _get_context_lines(path, 2, 2, context=0)
        assert len(result) == 1
        assert "second" in result[0]

    def test_file_not_found(self):
        result = _get_context_lines("/nonexistent/file.txt", 1, 5, context=2)
        assert result == []

    def test_colored_output(self):
        lines = ["hello world"] * 10
        path = _make_test_file(lines)
        pat = _build_highlight_re("hello")
        result = _get_context_lines(path, 3, 5, context=1, pat=pat, color=True)
        joined = "\n".join(result)
        assert _GREEN in joined  # line numbers
        assert _DIM in joined    # separator
        assert _BOLD_RED in joined  # highlighted match

    def test_no_color_output(self):
        lines = ["hello world"] * 10
        path = _make_test_file(lines)
        result = _get_context_lines(path, 3, 5, context=1, color=False)
        joined = "\n".join(result)
        assert "\033[" not in joined  # no ANSI codes


class TestFormatResult:
    def test_plain_output(self):
        r = _make_result(bm25_score=-5.0, dense_score=0.82)
        output = _format_result(r, context=0, color=False)
        assert "5-9" in output
        assert "bm25=-5.00" in output
        assert "dense=0.8200" in output
        assert "\033[" not in output

    def test_colored_output(self):
        r = _make_result(bm25_score=-5.0)
        output = _format_result(r, context=0, color=True)
        assert _MAGENTA in output

    def test_with_query_highlighting(self):
        lines = ["the quick brown fox"] * 20
        path = _make_test_file(lines)
        r = _make_result(file_path=path, start_line=5, end_line=7)
        output = _format_result(r, context=2, query="quick", color=True)
        assert _BOLD_RED in output

    def test_no_scores_when_zero(self):
        r = _make_result()
        output = _format_result(r, context=0, color=False)
        assert "bm25" not in output
        assert "dense" not in output

    def test_relative_path(self, monkeypatch, tmp_path):
        """File path shown relative to cwd when possible."""
        monkeypatch.chdir(tmp_path)
        abs_path = str(tmp_path / "corpus" / "test.txt")
        r = _make_result(file_path=abs_path)
        output = _format_result(r, context=0, color=False)
        assert output.startswith("corpus/test.txt:")


class TestDisplayWindowClustering:
    def test_display_window_matches_small_chunk(self):
        # For a small chunk, the window is symmetric: [start-context, end+context].
        assert _display_window(10, 12, context=2) == (8, 14)

    def test_display_window_truncates_large_chunk(self):
        # For a large chunk, _get_context_lines shows only the first (2*context+1) lines
        # of the chunk (plus context-before), so the display window ends at start+max_excerpt-1.
        assert _display_window(100, 300, context=2) == (98, 104)

    def test_clusters_adjacent_overlaps_same_file(self):
        r1 = _make_result(file_path="a.txt", start_line=10, end_line=10, bm25_score=-1.0)
        r2 = _make_result(file_path="a.txt", start_line=12, end_line=12, bm25_score=-1.0)
        r3 = _make_result(file_path="a.txt", start_line=100, end_line=100, bm25_score=-1.0)
        clusters = _cluster_overlapping_display_windows([r1, r2, r3], context=2)
        assert len(clusters) == 2
        assert len(clusters[0]["results"]) == 2
        assert len(clusters[1]["results"]) == 1

    def test_no_cross_file_merging(self):
        r1 = _make_result(file_path="a.txt", start_line=10, end_line=10, bm25_score=-1.0)
        r2 = _make_result(file_path="b.txt", start_line=11, end_line=11, bm25_score=-1.0)
        clusters = _cluster_overlapping_display_windows([r1, r2], context=10)
        assert len(clusters) == 2

    def test_out_of_order_disjoint_windows_do_not_merge(self):
        # In relevance-ranked output, line ranges can be out-of-order. Clustering must
        # only merge windows that actually overlap, not merely those that start earlier.
        r1 = _make_result(file_path="a.txt", start_line=100, end_line=100, bm25_score=-1.0)
        r2 = _make_result(file_path="a.txt", start_line=10, end_line=10, bm25_score=-1.0)
        clusters = _cluster_overlapping_display_windows([r1, r2], context=2)
        assert len(clusters) == 2


class TestSemanticHighlighting:
    def test_semantic_only_lines_are_marked(self):
        lines = [
            "Intro",
            "Do I really love her, or am I only pretending to myself?",
            "Outro",
        ]
        path = _make_test_file(lines)
        # Dense-only hit covering the English line; query is German (no lexical overlap).
        r = _make_result(
            file_path=path,
            start_line=2,
            end_line=2,
            bm25_score=0.0,
            dense_score=0.5,
        )
        ctx = _format_cluster_context(
            file_path=path,
            results=[r],
            win_start=1,
            win_end=3,
            query="Liebe ich sie",
            color=False,
        )
        # The hit line should be marked as semantic (~), not lexical (>).
        assert ctx[1].startswith("~")
        assert "love her" in ctx[1]
