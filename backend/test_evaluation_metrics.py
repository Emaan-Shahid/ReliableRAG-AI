"""
test_evaluation_metrics.py

Unit tests for evaluation/metrics.py with hand-computed expected values.
No index, model or API key needed. Run from backend/:

    python test_evaluation_metrics.py
    pytest test_evaluation_metrics.py
"""

import math
import sys

from evaluation import metrics as M


def close(a, b, tol=1e-6):
    return a is not None and abs(a - b) < tol


def test_precision_hit_and_reciprocal_rank():
    rel = [0, 1, 0, 1, 0]
    assert M.hit_at_k(rel, 5) == 1.0
    assert M.hit_at_k(rel, 1) == 0.0
    assert close(M.precision_at_k(rel, 5), 0.4)
    assert close(M.precision_at_k(rel, 2), 0.5)
    assert close(M.reciprocal_rank(rel), 0.5)
    assert M.reciprocal_rank([0, 0, 0]) == 0.0
    assert close(M.precision_at_k([1], 5), 0.2)  # fewer than k results: divide by k


def test_chunk_relevance_requires_eligibility():
    matches = [{0}, {0}, set()]
    assert M.chunk_relevance(matches, [True, True, True]) == [1, 1, 0]
    assert M.chunk_relevance(matches, [False, True, True]) == [0, 1, 0]  # wrong version


def test_page_gains_count_each_page_once():
    matches = [{0}, {0}, {1}]
    assert M.page_gains(matches, [True, True, True]) == [1, 0, 1]
    assert M.page_gains(matches, [False, True, True]) == [0, 1, 1]


def test_recall_at_k():
    matches = [{0}, {0}, {1}]
    ok = [True, True, True]
    assert close(M.recall_at_k(matches, ok, n_relevant=2, k=3), 1.0)
    assert close(M.recall_at_k(matches, ok, n_relevant=2, k=1), 0.5)
    assert M.recall_at_k(matches, ok, n_relevant=0, k=3) is None
    assert close(M.recall_at_k(matches, [False, False, False], 2, 3), 0.0)


def test_ndcg_at_k():
    # gains [1, 0, 1], two relevant pages:
    #   DCG = 1/log2(2) + 1/log2(4) = 1.5 ; IDCG = 1 + 1/log2(3)
    expected = 1.5 / (1 + 1 / math.log2(3))
    assert close(M.ndcg_at_k([1, 0, 1], n_relevant=2, k=3), expected)
    assert close(M.ndcg_at_k([1, 1], n_relevant=2, k=5), 1.0)       # perfect ranking
    assert close(M.ndcg_at_k([0, 0, 0, 0, 1], 1, 5), 1 / math.log2(6))
    assert M.ndcg_at_k([1], 0, 5) is None


def test_version_metrics():
    assert M.version_accuracy(["0.110.3", "0.95.0"], "0.110.3") == 1.0
    assert M.version_accuracy(["0.95.0", "0.110.3"], "0.110.3") == 0.0
    assert M.version_accuracy(["0.95.0"], None) is None      # unversioned collection
    assert M.version_accuracy([], "0.110.3") is None

    latest = [True, False, False, False]
    versioned = [True, True, True, True]
    assert close(M.outdated_rate(latest, versioned), 0.75)
    assert M.top1_outdated(latest, versioned) == 0.0
    assert M.top1_outdated([False, True], [True, True]) == 1.0

    # unversioned chunks are ignored, and an all-unversioned result is n/a
    assert close(M.outdated_rate([True, False, True], [True, True, False]), 0.5)
    assert M.outdated_rate([True], [False]) is None
    assert M.top1_outdated([True], [False]) is None


def test_versions_cited_respects_boundaries():
    known = ["0.110.3", "0.110.0", "0.95.0"]
    assert M.versions_cited("Use 0.110.3.", known) == ["0.110.3"]
    assert M.versions_cited("In version 0.95.0, and 0.110.3!", known) == ["0.110.3", "0.95.0"]
    assert M.versions_cited("version 0.110.30", known) == []        # longer number
    assert M.versions_cited("v10.110.3", known) == []               # embedded in another number
    assert M.versions_cited("nothing here", known) == []


def test_sources_cited():
    names = ["path-params.md", "body.md"]
    assert M.sources_cited("See Path-Params.md for details", names) == ["path-params.md"]
    assert M.sources_cited("see tutorial/body.md", names) == ["body.md"]
    assert M.sources_cited("the nobody.md file", names) == []       # boundary: not 'body.md'


def test_citation_metrics_and_hallucination_proxy():
    kwargs = dict(
        retrieved_versions=["0.110.3"],
        retrieved_names=["path-params.md"],
        known_versions=["0.110.3", "0.95.0"],
        known_names=["path-params.md", "body.md"],
        expected_version="0.110.3",
    )

    good = M.citation_metrics("Version 0.110.3, file path-params.md.", **kwargs)
    assert good["citation_given"] == 1.0 and good["citation_accuracy"] == 1.0
    assert good["hallucination"] == 0.0 and good["cites_expected_version"] == 1.0

    # cites a real version that was NOT retrieved -> counted as a bad citation
    bad = M.citation_metrics("From 0.95.0 and path-params.md.", **kwargs)
    assert close(bad["citation_accuracy"], 0.5)
    assert bad["hallucination"] == 1.0 and bad["cites_expected_version"] == 0.0

    none = M.citation_metrics("It depends.", **kwargs)
    assert none["citation_given"] == 0.0 and none["citation_accuracy"] is None
    assert none["hallucination"] == 0.0

    unversioned = M.citation_metrics("Version 0.110.3.", **{**kwargs, "expected_version": None})
    assert unversioned["cites_expected_version"] is None


def test_aggregation_ignores_missing_values():
    assert M.mean_ignore_none([1.0, None, 0.0, ""]) == 0.5
    assert M.mean_ignore_none([None, None]) is None
    rows = [{"a": 1.0, "b": None}, {"a": 0.0, "b": 0.5}]
    out = M.aggregate(rows, ["a", "b"])
    assert out["a"] == 0.5 and out["b"] == 0.5


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())