"""Tests for search, fusion, and post-processing."""

from zeteo.search import (
    SearchResult,
    reciprocal_rank_fusion,
    deduplicate_results,
    mmr_diversify,
)


def _make_result(chunk_id, file_path="test.txt", start=1, end=10, score=0.0, scale="fine"):
    return SearchResult(
        chunk_id=chunk_id,
        file_path=file_path,
        start_line=start,
        end_line=end,
        text=f"chunk {chunk_id}",
        scale=scale,
        bm25_score=score,
        final_score=score,
    )


class TestRRF:
    def test_single_list(self):
        results = [_make_result(1, score=-5.0), _make_result(2, score=-3.0)]
        fused = reciprocal_rank_fusion(results)
        assert len(fused) == 2
        assert fused[0].chunk_id == 1  # rank 1 gets higher RRF

    def test_multiple_lists(self):
        list1 = [_make_result(1, score=-5.0), _make_result(2, score=-3.0)]
        list2 = [_make_result(2, score=-6.0), _make_result(3, score=-1.0)]
        fused = reciprocal_rank_fusion(list1, list2)
        assert len(fused) == 3
        # Chunk 2 appears in both lists, should get highest RRF
        assert fused[0].chunk_id == 2

    def test_k_parameter(self):
        list1 = [_make_result(1)]
        fused = reciprocal_rank_fusion(list1, k=1)
        # With k=1, rank 0 item gets score 1/(1+1) = 0.5
        assert abs(fused[0].rrf_score - 0.5) < 0.01


class TestDedup:
    def test_no_overlap(self):
        results = [
            _make_result(1, start=1, end=10),
            _make_result(2, start=20, end=30),
        ]
        results[0].final_score = 1.0
        results[1].final_score = 0.5
        deduped = deduplicate_results(results)
        assert len(deduped) == 2

    def test_overlapping_removed(self):
        results = [
            _make_result(1, start=1, end=10),
            _make_result(2, start=3, end=12),
        ]
        results[0].final_score = 1.0
        results[1].final_score = 0.5
        deduped = deduplicate_results(results, overlap_threshold=0.5)
        assert len(deduped) == 1
        assert deduped[0].chunk_id == 1

    def test_different_files_kept(self):
        r1 = _make_result(1, file_path="a.txt", start=1, end=10)
        r2 = _make_result(2, file_path="b.txt", start=1, end=10)
        r1.final_score = 1.0
        r2.final_score = 0.5
        deduped = deduplicate_results([r1, r2])
        assert len(deduped) == 2


class TestMMR:
    def test_basic_diversification(self):
        results = []
        for i in range(20):
            r = _make_result(i, start=i * 5, end=i * 5 + 5)
            r.final_score = 1.0 / (i + 1)
            results.append(r)
        diversified = mmr_diversify(results, limit=5)
        assert len(diversified) == 5

    def test_respects_limit(self):
        results = [_make_result(i) for i in range(3)]
        for r in results:
            r.final_score = 1.0
        diversified = mmr_diversify(results, limit=10)
        assert len(diversified) == 3  # fewer than limit


class TestEvalMetrics:
    def test_recall_at_k(self):
        from eval.harness import recall_at_k

        expected = [(5, 15)]
        results = [
            {"start_line": 1, "end_line": 4},
            {"start_line": 10, "end_line": 20},
        ]
        assert recall_at_k(expected, results, k=1) == 0.0
        assert recall_at_k(expected, results, k=2) == 1.0

    def test_mrr(self):
        from eval.harness import mrr

        expected = [(10, 20)]
        results = [
            {"start_line": 1, "end_line": 5},
            {"start_line": 15, "end_line": 25},
        ]
        assert mrr(expected, results) == 0.5  # found at rank 2

    def test_ndcg(self):
        from eval.harness import ndcg_at_k

        expected = [(10, 20)]
        results = [{"start_line": 15, "end_line": 25}]
        assert ndcg_at_k(expected, results, k=1) == 1.0
