"""
test_reliable_retrieval_integration.py

Integration test for Phase 1: ReliabilityScorer + ConflictDetector wired into
VersionAwareRetriever, and the new ContextBuilder options.

Run from the backend/ folder (the index path is relative):

    python test_reliable_retrieval_integration.py     # readable report
    pytest test_reliable_retrieval_integration.py     # as a test suite

Uses the real FAISS index and embedding model. No Gemini calls are made.
"""

import sys
from functools import lru_cache

from packaging.version import InvalidVersion, Version

from rag.retrieval.version_aware_retriever import VersionAwareRetriever
from rag.generation.context_builder import ContextBuilder


QUESTIONS = [
    "How do I declare a path parameter in FastAPI?",
    "How do I use dependency injection with Depends?",
    "How do I run background tasks after returning a response?",
    "How do I define a response model?",
    "How do I handle startup and shutdown events?",
]

TOP_K = 5

REQUIRED_DOC_KEYS = (
    "text",
    "metadata",
    "faiss_rank",
    "faiss_score",
    "similarity",
    "reliability_score",
    "reliability_score_v2",
    "is_versioned",
    "is_latest",
    "rank",
)


@lru_cache(maxsize=1)
def get_retriever() -> VersionAwareRetriever:
    """Load the index once; it is expensive and shared by every check."""
    return VersionAwareRetriever()


def _versions(docs):
    return [d["metadata"]["version"] for d in docs]


def _parse(version):
    """Version or None: some collections are unversioned (e.g. 'google-genai')."""
    try:
        return Version(version)
    except (InvalidVersion, TypeError):
        return None


# ----------------------------------------------------------------------
# Backward compatibility
# ----------------------------------------------------------------------
def test_search_is_backward_compatible():
    """evaluator.py relies on: list of dicts with text + metadata.version."""
    docs = get_retriever().search(QUESTIONS[0], k=TOP_K)

    assert isinstance(docs, list)
    assert len(docs) == TOP_K

    for doc in docs:
        assert "text" in doc and "metadata" in doc
        assert "version" in doc["metadata"]

    # evaluator.py does exactly this:
    assert isinstance(docs[0]["metadata"]["version"], str)


def test_builder_build_alias_works_for_evaluator():
    docs = get_retriever().search(QUESTIONS[0], k=TOP_K)
    assert ContextBuilder().build(docs) == ContextBuilder().build_context(docs)


# ----------------------------------------------------------------------
# Sorting and annotations
# ----------------------------------------------------------------------
def test_documents_are_annotated():
    for question in QUESTIONS:
        result = get_retriever().retrieve(question, top_k=TOP_K)

        for doc in result.documents:
            for key in REQUIRED_DOC_KEYS:
                assert key in doc, f"missing {key!r}"

            assert 0.0 <= doc["similarity"] <= 1.0
            assert 0.0 <= doc["reliability_score"] <= 1.0
            assert 0.0 <= doc["reliability_score_v2"] <= 1.0
            assert isinstance(doc["is_latest"], bool)


def test_results_sorted_by_reliability_then_similarity():
    for question in QUESTIONS:
        docs = get_retriever().retrieve(question, top_k=TOP_K).documents

        for a, b in zip(docs, docs[1:]):
            assert a["reliability_score"] > b["reliability_score"] or (
                a["reliability_score"] == b["reliability_score"]
                and a["similarity"] >= b["similarity"]
            ), "documents are not sorted by (reliability, similarity)"

        assert [d["rank"] for d in docs] == list(range(1, len(docs) + 1))


def test_is_latest_matches_independent_corpus_latest():
    """Checked against a max() computed here, not the retriever's catalog."""
    retriever = get_retriever()

    corpus_latest = {}
    for item in retriever.metadata:
        meta = item["metadata"]
        parsed = _parse(meta["version"])
        if parsed is None:
            continue  # unversioned collection, handled separately
        tech = meta["technology"]
        if tech not in corpus_latest or parsed > _parse(corpus_latest[tech]):
            corpus_latest[tech] = meta["version"]

    for question in QUESTIONS:
        for doc in retriever.retrieve(question, top_k=TOP_K).documents:
            meta = doc["metadata"]

            if _parse(meta["version"]) is None:
                assert doc["is_versioned"] is False
                assert doc["is_latest"] is True
            else:
                assert doc["is_versioned"] is True
                expected = meta["version"] == corpus_latest[meta["technology"]]
                assert doc["is_latest"] == expected


def test_v2_ranking_option():
    result = get_retriever().retrieve(
        QUESTIONS[0], top_k=TOP_K, rank_by="reliability_v2"
    )
    docs = result.documents

    for a, b in zip(docs, docs[1:]):
        assert a["reliability_score_v2"] > b["reliability_score_v2"] or (
            a["reliability_score_v2"] == b["reliability_score_v2"]
            and a["similarity"] >= b["similarity"]
        )

    assert result.ranking == "reliability_v2"

    try:
        get_retriever().retrieve(QUESTIONS[0], rank_by="nonsense")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid rank_by should raise ValueError")


# ----------------------------------------------------------------------
# Unversioned collections (regression: 'google-genai' used to crash retrieve)
# ----------------------------------------------------------------------
def test_unversioned_documents_do_not_break_the_pipeline():
    retriever = get_retriever()

    unversioned = [
        item for item in retriever.metadata if _parse(item["metadata"]["version"]) is None
    ]
    if not unversioned:
        print("      (index has no unversioned chunks; nothing to exercise)")
        return

    # Query with the chunk's own text so it is guaranteed to be retrieved.
    query = unversioned[0]["text"][:300]
    result = retriever.retrieve(query, top_k=TOP_K)  # must not raise

    found = [d for d in result.documents if not d["is_versioned"]]
    assert found, "the chunk used as the query should have been retrieved"

    for doc in found:
        assert doc["reliability_score"] == 1.0, "unversioned docs must not be penalised"
        assert doc["is_latest"] is True

    # Conflict / warnings reflect versioned documents only.
    versioned = {d["metadata"]["version"] for d in result.documents if d["is_versioned"]}
    assert set(result.conflict["versions"]) == versioned

    # ContextBuilder must cope as well.
    context = ContextBuilder().build_context(
        result.documents, retrieval=result, include_reliability=True
    )
    assert isinstance(context, str) and context


# ----------------------------------------------------------------------
# Conflict detection and warnings
# ----------------------------------------------------------------------
def test_conflict_and_warnings_are_consistent_with_documents():
    retriever = get_retriever()
    # Count only technologies that have parseable versions.
    single_technology = (
        len([t for t, versions in retriever.version_catalog.items() if versions]) == 1
    )

    for question in QUESTIONS:
        result = retriever.retrieve(question, top_k=TOP_K)
        versioned = [d for d in result.documents if d["is_versioned"]]
        retrieved = sorted(set(_versions(versioned)), key=Version, reverse=True)

        assert result.conflict["versions"] == retrieved
        assert result.conflict["latest"] == (retrieved[0] if retrieved else None)
        assert result.conflict["conflict"] == (len(retrieved) > 1)

        if single_technology:
            # CitationFormatter reads warnings[0]["older"]
            assert bool(result.warnings) == result.conflict["conflict"]

            if result.warnings:
                warning = result.warnings[0]
                assert warning["latest"] == result.conflict["latest"]
                assert [warning["latest"]] + warning["older"] == retrieved


def test_single_result_has_no_conflict():
    result = get_retriever().retrieve(QUESTIONS[0], top_k=1)
    assert len(result) == 1
    assert result.conflict["conflict"] is False
    assert result.warnings == []


# ----------------------------------------------------------------------
# Standard-RAG baseline and over-fetch
# ----------------------------------------------------------------------
def test_baseline_keeps_faiss_order_and_same_document_set():
    retriever = get_retriever()

    for question in QUESTIONS:
        baseline = retriever.retrieve(question, top_k=TOP_K, use_reliability=False)
        reliable = retriever.retrieve(question, top_k=TOP_K, use_reliability=True)

        ranks = [d["faiss_rank"] for d in baseline.documents]
        assert ranks == sorted(ranks), "baseline must keep FAISS order"

        # Default (no over-fetch): same retrieved SET, only the order differs.
        assert {d["faiss_rank"] for d in baseline.documents} == {
            d["faiss_rank"] for d in reliable.documents
        }

        # Baseline is still annotated so outdated retrieval can be measured.
        assert all("is_latest" in d for d in baseline.documents)
        assert baseline.reliability_enabled is False


def test_candidate_k_never_lowers_average_reliability():
    retriever = get_retriever()

    for question in QUESTIONS:
        narrow = retriever.retrieve(question, top_k=TOP_K).documents
        wide = retriever.retrieve(question, top_k=TOP_K, candidate_k=20).documents

        assert len(wide) == TOP_K

        narrow_avg = sum(d["reliability_score"] for d in narrow) / len(narrow)
        wide_avg = sum(d["reliability_score"] for d in wide) / len(wide)
        assert wide_avg >= narrow_avg


# ----------------------------------------------------------------------
# Safety of the shared in-memory store
# ----------------------------------------------------------------------
def test_metadata_store_is_not_polluted():
    retriever = get_retriever()

    for question in QUESTIONS:
        retriever.retrieve(question, top_k=TOP_K)

    polluted = [
        key
        for item in retriever.metadata
        for key in ("reliability_score", "similarity", "is_latest", "rank")
        if key in item
    ]
    assert not polluted, "scoring leaked into the cached metadata store"


# ----------------------------------------------------------------------
# ContextBuilder integration
# ----------------------------------------------------------------------
def test_context_builder_default_vs_reliability_mode():
    result = get_retriever().retrieve(QUESTIONS[0], top_k=TOP_K)
    builder = ContextBuilder()

    default_context = builder.build_context(result.documents)
    assert "VERSION INFORMATION" not in default_context
    assert "Reliability Score" not in default_context

    rich_context = builder.build_context(
        result.documents, retrieval=result, include_reliability=True
    )
    assert "VERSION INFORMATION" in rich_context
    assert "Reliability Score" in rich_context
    assert "Version Status" in rich_context

    latest = next(iter(result.latest_versions.values()))
    assert latest in rich_context

    warning = builder.build_warning(result)
    assert warning is None or isinstance(warning, str)

    if result.conflict["conflict"]:
        assert warning is not None


# ----------------------------------------------------------------------
# Runner / readable report
# ----------------------------------------------------------------------
def _print_report():
    retriever = get_retriever()
    builder = ContextBuilder()

    print("\n" + "=" * 70)
    print("READABLE REPORT")
    print("=" * 70)

    first_result = None

    for question in QUESTIONS:
        result = retriever.retrieve(question, top_k=TOP_K)
        first_result = first_result or result

        print(f"\nQ: {question}")
        print(
            f"   conflict={result.conflict['conflict']}  "
            f"versions={result.conflict['versions']}  "
            f"corpus_latest={result.latest_versions}"
        )
        print("   rank  version   sim    reliab  v2     latest  faiss_rank")

        for d in result.documents:
            print(
                f"   {d['rank']:<5} {d['metadata']['version']:<9} "
                f"{d['similarity']:.3f}  {d['reliability_score']:.2f}    "
                f"{d['reliability_score_v2']:.3f}  "
                f"{str(d['is_latest']):<7} {d['faiss_rank']}"
            )

    print("\n" + "=" * 70)
    print("CONTEXT SENT TO THE LLM (first question, reliability mode)")
    print("=" * 70)
    print(
        builder.build_context(
            first_result.documents, retrieval=first_result, include_reliability=True
        )
    )
    print("Warning string:", builder.build_warning(first_result))


def main() -> int:
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]

    failures = 0

    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # report every failure, not just the first
            failures += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")

    print(f"\n{len(tests) - failures}/{len(tests)} checks passed")

    _print_report()

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())