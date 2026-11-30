"""
reliability_scorer.py

Reliability scoring for retrieved documentation chunks.

V1 (``score``)     : version recency only (original behaviour, preserved).
V2 (``score_v2``)  : weighted mix of semantic similarity, version recency
                     and metadata quality (opt-in, for ablation studies).

Key improvement over the original implementation
------------------------------------------------
Recency used to be computed only among the *retrieved* documents, so a
top-K containing only the oldest version still scored 1.0. Callers can now
pass ``known_versions`` (all versions in the corpus) so recency is measured
against the whole corpus. Without it, behaviour is unchanged.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Union

from packaging.version import InvalidVersion, Version

# Either a flat collection of versions (applied to every technology)
# or a mapping {technology: versions}.
KnownVersions = Union[Iterable[str], Mapping[str, Iterable[str]]]


@dataclass(frozen=True)
class ReliabilityWeights:
    """
    Weights for the V2 score. Kept in a config object so they can be
    ablated and reported in the paper. Defaults are placeholders,
    NOT tuned values.
    """

    similarity: float = 0.5
    recency: float = 0.4
    metadata_quality: float = 0.1

    def __post_init__(self):
        if min(self.similarity, self.recency, self.metadata_quality) < 0:
            raise ValueError("Reliability weights must be non-negative")


class ReliabilityScorer:
    """
    Computes a reliability score for each retrieved document.

    Scores are written into the document dicts in place (as before) and the
    same list is returned, so existing callers keep working.
    """

    # Fields a well-formed chunk is expected to carry in its metadata.
    REQUIRED_FIELDS = ("technology", "version", "source", "document_type")

    def __init__(self, weights: Optional[ReliabilityWeights] = None):
        self.weights = weights or ReliabilityWeights()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _sort_versions(versions: Iterable[str]) -> List[str]:
        """Sort version strings newest-first; invalid ones are dropped."""
        parsed: Dict[str, Version] = {}
        for v in versions:
            try:
                parsed[v] = Version(v)
            except (InvalidVersion, TypeError):
                continue
        return sorted(parsed, key=parsed.get, reverse=True)

    def _version_table(
        self,
        docs: List[dict],
        known_versions: Optional[KnownVersions],
    ) -> Dict[Optional[str], List[str]]:
        """
        Build {technology: [versions newest-first]}.

        The pool always includes the retrieved versions, so every retrieved
        document can be ranked even if ``known_versions`` is incomplete.
        """
        observed: Dict[Optional[str], set] = {}
        for doc in docs:
            meta = doc["metadata"]
            observed.setdefault(meta.get("technology"), set()).add(
                meta.get("version")
            )

        table: Dict[Optional[str], List[str]] = {}
        for tech, seen in observed.items():
            if known_versions is None:
                pool = set(seen)
            elif isinstance(known_versions, Mapping):
                pool = set(known_versions.get(tech, ())) | seen
            else:
                pool = set(known_versions) | seen
            table[tech] = self._sort_versions(pool)
        return table

    @staticmethod
    def _recency(version: str, ordered: List[str]) -> float:
        """
        1.0 for the newest version, 0.0 for the oldest, linear by rank.

        A technology with NO parseable versions (an unversioned collection,
        e.g. version label "google-genai") has nothing newer than any of its
        documents, so it scores 1.0 rather than being penalised as oldest.
        """
        if not ordered:
            return 1.0
        if version not in ordered:  # unparseable version in a versioned tech
            return 0.0
        if len(ordered) == 1:
            return 1.0
        return 1 - ordered.index(version) / (len(ordered) - 1)

    def _metadata_quality(self, meta: dict) -> float:
        """Fraction of quality checks passed (required fields + valid version)."""
        checks = [bool(meta.get(field)) for field in self.REQUIRED_FIELDS]
        try:
            Version(meta.get("version"))
            checks.append(True)
        except (InvalidVersion, TypeError):
            checks.append(False)
        return sum(checks) / len(checks)

    # ------------------------------------------------------------------
    # V1: version recency only
    # ------------------------------------------------------------------
    def score(
        self,
        retrieved_docs: List[dict],
        known_versions: Optional[KnownVersions] = None,
    ) -> List[dict]:
        """
        Adds ``reliability_score`` (recency, 0..1) to each document.

        known_versions: optional corpus-wide versions. Omit for the original
        behaviour (recency relative to the retrieved set only).
        """
        if not retrieved_docs:
            return []

        table = self._version_table(retrieved_docs, known_versions)

        for doc in retrieved_docs:
            meta = doc["metadata"]
            recency = self._recency(
                meta.get("version"), table[meta.get("technology")]
            )
            doc["reliability_score"] = round(recency, 3)

        return retrieved_docs

    # ------------------------------------------------------------------
    # V2: similarity + recency + metadata quality
    # ------------------------------------------------------------------
    def score_v2(
        self,
        retrieved_docs: List[dict],
        known_versions: Optional[KnownVersions] = None,
    ) -> List[dict]:
        """
        Adds ``recency_score``, ``metadata_quality`` and
        ``reliability_score_v2`` to each document. V1's
        ``reliability_score`` is left untouched.

        If a document has no ``similarity`` (0..1), the remaining weights
        are renormalised instead of treating similarity as zero.
        """
        if not retrieved_docs:
            return []

        table = self._version_table(retrieved_docs, known_versions)
        w = self.weights

        for doc in retrieved_docs:
            meta = doc["metadata"]

            recency = self._recency(
                meta.get("version"), table[meta.get("technology")]
            )
            quality = self._metadata_quality(meta)

            components = {
                "recency": (w.recency, recency),
                "metadata_quality": (w.metadata_quality, quality),
            }

            similarity = doc.get("similarity")
            if similarity is not None:
                clipped = min(max(float(similarity), 0.0), 1.0)
                components["similarity"] = (w.similarity, clipped)

            total_weight = sum(wt for wt, _ in components.values())
            combined = (
                sum(wt * value for wt, value in components.values())
                / total_weight
                if total_weight > 0
                else 0.0
            )

            doc["recency_score"] = round(recency, 3)
            doc["metadata_quality"] = round(quality, 3)
            doc["reliability_score_v2"] = round(combined, 3)

        return retrieved_docs