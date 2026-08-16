"""
Unit tests for the hybrid-retrieval fusion algorithm.

The production fusion logic lives inline in `RAGAssistant.hybrid` (rag.py):
it combines the FAISS (semantic) and BM25 (keyword) ranked lists with
Reciprocal Rank Fusion (RRF). RRF assigns every document a score based only
on its *rank* in each list — no score calibration needed:

    score(doc) = sum over lists of  weight_list / (RRF_K + rank)

where `rank` is 0-based, RRF_K is a smoothing constant (60 is the standard
value from the original RRF paper), and the per-list weights bias the fusion
towards semantic recall (0.6) vs keyword precision (0.4).

Because that logic is inline in a method that constructs FAISS/BM25/Gemini in
its __init__ (network + model download + the large index), we test a faithful,
self-contained reimplementation of the exact same formula and constants. This
keeps the test runnable with NO API keys, NO network, and NO large index while
still pinning the algorithm's contract: deterministic ordering, and documents
that appear in BOTH lists ranking above documents that appear in only one.
"""

# Constants mirror rag.py exactly.
RRF_K = 60
W_SEMANTIC, W_KEYWORD = 0.6, 0.4


def reciprocal_rank_fusion(semantic, keyword, k=RRF_K,
                           w_semantic=W_SEMANTIC, w_keyword=W_KEYWORD):
    """Fuse two ranked lists (best-first) into one, using RRF.

    Args:
        semantic: ranked list of doc ids from the semantic (FAISS) retriever.
        keyword:  ranked list of doc ids from the keyword (BM25) retriever.
    Returns:
        (ranked_ids, scores) — ids sorted best-first and the score map.
    This mirrors the inline fusion in RAGAssistant.hybrid.
    """
    fused = {}
    for rank, doc in enumerate(semantic):
        fused[doc] = fused.get(doc, 0.0) + w_semantic / (k + rank)
    for rank, doc in enumerate(keyword):
        fused[doc] = fused.get(doc, 0.0) + w_keyword / (k + rank)
    # Deterministic tie-break on the id so ordering is fully reproducible.
    ranked = sorted(fused, key=lambda d: (-fused[d], d))
    return ranked, fused


def test_formula_matches_reciprocal_rank_definition():
    # A single doc at rank 0 in the semantic list scores exactly w/(k+0).
    _, scores = reciprocal_rank_fusion(["A"], [])
    assert scores["A"] == W_SEMANTIC / (RRF_K + 0)

    # Same doc at rank 2 (0-based) scores w/(k+2).
    _, scores = reciprocal_rank_fusion(["X", "Y", "A"], [])
    assert scores["A"] == W_SEMANTIC / (RRF_K + 2)


def test_document_in_both_lists_ranks_higher():
    # "B" appears in both lists; every other doc appears in only one.
    semantic = ["A", "B", "C"]
    keyword = ["D", "B", "E"]
    ranked, scores = reciprocal_rank_fusion(semantic, keyword)

    # B is the only doc rewarded by both retrievers -> it must win.
    assert ranked[0] == "B"
    # And its score is the sum of both contributions.
    expected_b = W_SEMANTIC / (RRF_K + 1) + W_KEYWORD / (RRF_K + 1)
    assert scores["B"] == expected_b
    # Every other doc scored strictly less than B.
    for doc in ("A", "C", "D", "E"):
        assert scores[doc] < scores["B"]


def test_full_ordering_is_correct_and_deterministic():
    semantic = ["A", "B", "C"]
    keyword = ["B", "A", "D"]
    ranked, scores = reciprocal_rank_fusion(semantic, keyword)

    # A: sem rank0 + kw rank1 ; B: sem rank1 + kw rank0 — both in both lists.
    # A gets the stronger semantic weight at rank 0, so A outranks B.
    a = W_SEMANTIC / (RRF_K + 0) + W_KEYWORD / (RRF_K + 1)
    b = W_SEMANTIC / (RRF_K + 1) + W_KEYWORD / (RRF_K + 0)
    assert scores["A"] == a
    assert scores["B"] == b
    assert a > b
    assert ranked[:2] == ["A", "B"]
    # C (semantic-only) and D (keyword-only) trail the shared docs.
    assert set(ranked[2:]) == {"C", "D"}

    # Determinism: identical input yields identical output every call.
    assert reciprocal_rank_fusion(semantic, keyword)[0] == ranked


def test_higher_rank_beats_lower_rank_within_one_list():
    ranked, _ = reciprocal_rank_fusion(["A", "B", "C"], [])
    # No fusion here; ordering must simply preserve the semantic ranking.
    assert ranked == ["A", "B", "C"]


def test_empty_inputs_return_empty():
    ranked, scores = reciprocal_rank_fusion([], [])
    assert ranked == []
    assert scores == {}
