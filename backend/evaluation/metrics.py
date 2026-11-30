"""
metrics.py

Pure evaluation functions for ReliableRAG. No I/O, no project imports, so they
are easy to unit-test and reuse for any documentation collection.

Relevance model
---------------
A benchmark question lists ``relevant_sources`` (documentation PAGES). For each
retrieved chunk the evaluator computes ``matches``: the set of indices of the
relevant_sources that the chunk's source file matches. A chunk is then

  * eligible  - allowed to count as relevant. In the strict, version-aware
                setting this means "comes from the expected version"; in the
                topical (version-agnostic) setting every chunk is eligible.
  * relevant  - eligible AND matches at least one relevant source.

Chunk-level relevance feeds Precision@K, Hit@K and MRR. Page-level gain (a page
only counts the first time it is retrieved) feeds Recall@K and nDCG@K, so
retrieving the same page five times is not rewarded five times.

Citation / hallucination metrics are CITATION-LEVEL PROXIES computed from the
answer text (which versions and files it names versus what was retrieved). They
do not judge whether every sentence is semantically supported.
"""

import math
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set


# ----------------------------------------------------------------------
# Ranking metrics
# ----------------------------------------------------------------------
def chunk_relevance(
    matches: Sequence[Set[int]], eligible: Sequence[bool]
) -> List[int]:
    """1 for every chunk that is eligible and matches a relevant source."""
    return [1 if (ok and m) else 0 for m, ok in zip(matches, eligible)]


def page_gains(matches: Sequence[Set[int]], eligible: Sequence[bool]) -> List[int]:
    """1 only when a chunk covers a relevant page not already covered above it."""
    seen: Set[int] = set()
    gains: List[int] = []

    for m, ok in zip(matches, eligible):
        new = (m - seen) if ok else set()
        gains.append(1 if new else 0)
        seen |= new

    return gains


def hit_at_k(relevance: Sequence[int], k: int) -> float:
    """1.0 if any of the top-k chunks is relevant (Retrieval Accuracy)."""
    return 1.0 if any(relevance[:k]) else 0.0


def precision_at_k(relevance: Sequence[int], k: int) -> float:
    """Relevant chunks in the top-k divided by k."""
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(1 for r in relevance[:k] if r) / k


def reciprocal_rank(relevance: Sequence[int], k: Optional[int] = None) -> float:
    """1 / rank of the first relevant chunk (0.0 if none)."""
    top = relevance if k is None else relevance[:k]
    for rank, rel in enumerate(top, start=1):
        if rel:
            return 1.0 / rank
    return 0.0


def recall_at_k(
    matches: Sequence[Set[int]],
    eligible: Sequence[bool],
    n_relevant: int,
    k: int,
) -> Optional[float]:
    """Share of the relevant pages covered by the top-k. None if no ground truth."""
    if n_relevant <= 0:
        return None

    covered: Set[int] = set()
    for m, ok in zip(matches[:k], eligible[:k]):
        if ok:
            covered |= m

    return len(covered) / n_relevant


def ndcg_at_k(gains: Sequence[int], n_relevant: int, k: int) -> Optional[float]:
    """Binary-gain nDCG over page gains. None if no ground truth."""
    if n_relevant <= 0:
        return None

    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, n_relevant)))

    return dcg / ideal if ideal > 0 else 0.0


# ----------------------------------------------------------------------
# Version metrics
# ----------------------------------------------------------------------
def version_accuracy(
    versions: Sequence[str], expected: Optional[str]
) -> Optional[float]:
    """1.0 if the top-ranked chunk is from the expected version. None if n/a."""
    if expected is None or not versions:
        return None
    return 1.0 if versions[0] == expected else 0.0


def outdated_rate(
    is_latest: Sequence[bool], is_versioned: Sequence[bool]
) -> Optional[float]:
    """
    Share of retrieved VERSIONED chunks that are not from the latest version.
    Unversioned chunks are ignored. None if no versioned chunk was retrieved.
    """
    flags = [not latest for latest, versioned in zip(is_latest, is_versioned) if versioned]
    return sum(flags) / len(flags) if flags else None


def top1_outdated(
    is_latest: Sequence[bool], is_versioned: Sequence[bool]
) -> Optional[float]:
    """1.0 if the top-ranked chunk is an outdated version. None if n/a."""
    if not is_latest or not is_versioned[0]:
        return None
    return 0.0 if is_latest[0] else 1.0


# ----------------------------------------------------------------------
# Citation / hallucination proxies (answer-text based)
# ----------------------------------------------------------------------
def versions_cited(text: str, known_versions: Iterable[str]) -> List[str]:
    """Known corpus versions that the answer mentions (exact, boundary-safe)."""
    found = []
    for version in sorted(set(known_versions)):
        pattern = rf"(?<![\w.]){re.escape(version)}(?!\w|\.\d)"
        if re.search(pattern, text):
            found.append(version)
    return found


def sources_cited(text: str, known_names: Iterable[str]) -> List[str]:
    """Known documentation file names (e.g. 'path-params.md') named in the answer."""
    lowered = text.casefold()
    found = []
    for name in sorted(set(known_names)):
        if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", lowered):
            found.append(name)
    return found


def citation_metrics(
    answer: str,
    retrieved_versions: Iterable[str],
    retrieved_names: Iterable[str],
    known_versions: Iterable[str],
    known_names: Iterable[str],
    expected_version: Optional[str],
) -> Dict[str, Optional[float]]:
    """
    citation_given          1 if the answer names any version or file
    citation_accuracy       share of named versions/files that were really retrieved
                            (None when the answer names nothing)
    hallucination           1 if it names a version/file that was NOT retrieved
    cites_expected_version  1 if it names the expected version (None if n/a)
    """
    got_versions = set(retrieved_versions)
    got_names = {n.casefold() for n in retrieved_names}

    cited_v = versions_cited(answer, known_versions)
    cited_s = sources_cited(answer, known_names)

    supported = sum(v in got_versions for v in cited_v) + sum(
        s in got_names for s in cited_s
    )
    total = len(cited_v) + len(cited_s)

    return {
        "citation_given": 1.0 if total else 0.0,
        "citation_accuracy": supported / total if total else None,
        "hallucination": 1.0 if supported < total else 0.0,
        "cites_expected_version": (
            None if expected_version is None
            else (1.0 if expected_version in cited_v else 0.0)
        ),
    }


# ----------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------
def mean_ignore_none(values: Iterable[Optional[float]]) -> Optional[float]:
    """Mean of the numeric values; None and empty strings are skipped."""
    vals = [float(v) for v in values if v is not None and v != ""]
    return sum(vals) / len(vals) if vals else None


def aggregate(
    rows: Sequence[Mapping[str, object]], metric_names: Sequence[str]
) -> Dict[str, Optional[float]]:
    """Mean of each metric over the rows (None-aware)."""
    return {name: mean_ignore_none(row.get(name) for row in rows) for name in metric_names}