"""Tests for Reciprocal Rank Fusion — the pure core of hybrid retrieval, and the
one piece whose ordering must be deterministic across arms with incomparable
scores. No database or ONNX models involved."""

from __future__ import annotations

from groundwork.retrieval.fusion import reciprocal_rank_fusion

K = 60


def test_empty_input() -> None:
    assert reciprocal_rank_fusion([], K) == []
    assert reciprocal_rank_fusion([[], []], K) == []


def test_single_list_preserves_order() -> None:
    fused = reciprocal_rank_fusion([[3, 1, 2]], K)
    assert [cid for cid, _ in fused] == [3, 1, 2]


def test_score_is_sum_of_reciprocal_ranks() -> None:
    # Item 1: rank 1 in list A, rank 2 in list B.
    fused = dict(reciprocal_rank_fusion([[1, 2], [2, 1]], K))
    assert fused[1] == 1.0 / (K + 1) + 1.0 / (K + 2)
    assert fused[2] == 1.0 / (K + 2) + 1.0 / (K + 1)


def test_agreement_across_lists_wins() -> None:
    # `hero` is #2 on both arms; each arm has its own confident but unshared #1.
    # RRF rewards the item both arms agree on, which is the whole point.
    dense = [10, 42]
    lexical = [20, 42]
    ranking = [cid for cid, _ in reciprocal_rank_fusion([dense, lexical], K)]
    assert ranking[0] == 42


def test_ties_break_by_ascending_id() -> None:
    # Two items each appearing once at rank 1 tie on score; id order decides.
    fused = reciprocal_rank_fusion([[5], [2]], K)
    assert [cid for cid, _ in fused] == [2, 5]


def test_lower_k_sharpens_top_rank_advantage() -> None:
    lists = [[1, 2], [2, 3]]
    sharp = dict(reciprocal_rank_fusion(lists, k=1))
    flat = dict(reciprocal_rank_fusion(lists, k=1000))
    # Item 2 (rank 1 in the second list) pulls further ahead of item 1 as k shrinks.
    assert sharp[2] - sharp[1] > flat[2] - flat[1]
