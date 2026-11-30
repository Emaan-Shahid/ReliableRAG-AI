"""
version_aware_retriever.py

Version-aware FAISS retriever for ReliableRAG.

Pipeline inside this class
--------------------------
Question -> embedding -> FAISS search -> similarity (0..1)
         -> reliability scoring (V1 recency + V2 combined)
         -> sort by reliability -> conflict detection -> version warnings

Backward compatibility
----------------------
* ``VersionAwareRetriever(index_path=..., metadata_path=...)`` still works.
* ``search(query, k)`` still returns a plain list of document dicts that
  contain "text" and "metadata". Documents now also carry extra keys
  (similarity, reliability_score, ...) and are sorted by reliability.
  Pass ``use_reliability=False`` to get the original FAISS order.
* ``retrieve(...)`` is the new structured API (returns RetrievalResult).
"""

import pickle
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Union

import faiss
import numpy as np
from packaging.version import InvalidVersion, Version

from rag.vectorstore.embeddings import EmbeddingModel
from rag.retrieval.version_ranker import VersionRanker
from rag.retrieval.reliability_scorer import ReliabilityScorer
from rag.retrieval.conflict_detector import ConflictDetector
from rag.retrieval.version_filter import VersionFilter


# Supported values for the ``rank_by`` argument of retrieve().
RANKINGS = ("reliability", "reliability_v2")


@dataclass
class RetrievalResult:
    """
    Structured output of VersionAwareRetriever.retrieve().

    Supports both attribute access (result.documents) and dict-style access
    (result["documents"]). Integer indexing and iteration go to the
    documents, so ``result[0]`` and ``for doc in result`` also work.
    """

    query: str
    documents: List[Dict[str, Any]]
    conflict: Dict[str, Any]          # {conflict, versions, latest}
    warnings: List[Dict[str, Any]]    # VersionFilter.detect_outdated format
    latest_versions: Dict[str, str]   # newest version in the CORPUS per technology
    ranking: str = "reliability"
    reliability_enabled: bool = True

    def __len__(self) -> int:
        return len(self.documents)

    def __iter__(self):
        return iter(self.documents)

    def __getitem__(self, key: Union[int, str]):
        if isinstance(key, int):
            return self.documents[key]
        if key in {f.name for f in fields(self)}:
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


class VersionAwareRetriever:
    """
    FAISS retriever that understands documentation versions.

    Each returned document is a COPY of the stored chunk with extra keys:
        faiss_rank, faiss_score, similarity,
        reliability_score, recency_score, metadata_quality,
        reliability_score_v2, is_versioned, is_latest, rank
    Copying matters: scorers write into the dicts they receive, and the
    originals live in self.metadata for the whole process lifetime.
    """

    def __init__(
        self,
        index_path: str = "vector_db/index.faiss",
        metadata_path: str = "vector_db/metadata.pkl",
        reliability_scorer: Optional[ReliabilityScorer] = None,
        conflict_detector: Optional[ConflictDetector] = None,
        version_filter: Optional[VersionFilter] = None,
        use_query_instruction: bool = True,
    ):
        """
        use_query_instruction:
            True  -> embedder.encode_query() (BGE query instruction applied)
            False -> embedder.encode([query]) (the original behaviour; use
                     this to reproduce earlier top-K results exactly)
        """

        print("Loading FAISS database...")

        self.index = faiss.read_index(index_path)

        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

        # Auto-detect the distance metric so similarity is always cosine-like
        # in [0, 1] whichever index type was built.
        self.metric_type = self.index.metric_type
        if self.metric_type not in (faiss.METRIC_INNER_PRODUCT, faiss.METRIC_L2):
            raise ValueError(
                f"Unsupported FAISS metric type: {self.metric_type}. "
                "Only inner product and L2 are supported."
            )

        self.embedder = EmbeddingModel()
        self.use_query_instruction = use_query_instruction

        self.version_ranker = VersionRanker()
        self.reliability_scorer = reliability_scorer or ReliabilityScorer()
        self.conflict_detector = conflict_detector or ConflictDetector()
        self.version_filter = version_filter or VersionFilter()

        # Corpus-wide version catalog: recency must be measured against ALL
        # indexed versions, not only the ones that happened to be retrieved.
        self.version_catalog: Dict[str, List[str]] = self._build_version_catalog()
        self.latest_versions: Dict[str, str] = {
            tech: versions[0]
            for tech, versions in self.version_catalog.items()
            if versions
        }

        metric_name = (
            "inner product"
            if self.metric_type == faiss.METRIC_INNER_PRODUCT
            else "L2"
        )
        print(f"Index metric: {metric_name} | vectors: {self.index.ntotal}")
        print(f"Corpus versions: {self.version_catalog}")
        print("Version-aware retriever ready!")

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def _build_version_catalog(self) -> Dict[str, List[str]]:
        """Return {technology: [versions newest-first]} from stored metadata."""
        seen: Dict[str, set] = {}

        for item in self.metadata:
            meta = item["metadata"]
            tech, ver = meta.get("technology"), meta.get("version")
            if tech is None or ver is None:
                continue
            seen.setdefault(tech, set()).add(ver)

        catalog: Dict[str, List[str]] = {}
        for tech, versions in seen.items():
            parsed = {}
            for v in versions:
                try:
                    parsed[v] = Version(v)
                except InvalidVersion:
                    continue  # unparseable versions cannot be ranked
            catalog[tech] = sorted(parsed, key=parsed.get, reverse=True)
        return catalog

    # ------------------------------------------------------------------
    # Search helpers
    # ------------------------------------------------------------------
    def _embed(self, query: str) -> np.ndarray:
        """Encode the query into a contiguous float32 array of shape (1, d)."""
        if self.use_query_instruction:
            vector = self.embedder.encode_query(query)
        else:
            vector = self.embedder.encode([query])

        vector = np.asarray(vector, dtype="float32").reshape(1, -1)
        return np.ascontiguousarray(vector)

    def _to_similarity(self, raw_score: float) -> float:
        """
        Convert a raw FAISS score to cosine similarity clipped to [0, 1].

        Embeddings are L2-normalised, so:
          inner product -> score IS the cosine similarity
          L2            -> FAISS returns SQUARED distance d2 = 2 - 2*cos,
                           hence cos = 1 - d2 / 2
        """
        if self.metric_type == faiss.METRIC_INNER_PRODUCT:
            similarity = raw_score
        else:
            similarity = 1.0 - raw_score / 2.0
        return float(min(max(similarity, 0.0), 1.0))

    def _faiss_search(self, query: str, n: int) -> List[Dict[str, Any]]:
        """Run FAISS and return annotated COPIES of the matching chunks."""
        n = min(n, self.index.ntotal)
        scores, ids = self.index.search(self._embed(query), n)

        hits: List[Dict[str, Any]] = []

        for rank, (idx, raw) in enumerate(zip(ids[0], scores[0]), start=1):
            if idx < 0:  # FAISS pads with -1 when fewer results exist
                continue

            item = self.metadata[int(idx)]

            doc = {**item, "metadata": dict(item["metadata"])}
            doc["faiss_rank"] = rank
            doc["faiss_score"] = float(raw)
            doc["similarity"] = self._to_similarity(float(raw))
            hits.append(doc)

        return hits

    @staticmethod
    def _is_versioned(version: Any) -> bool:
        """True when the version label is a parseable version number."""
        try:
            Version(version)
            return True
        except (InvalidVersion, TypeError):
            return False

    def _detect_conflict(self, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """ConflictDetector crashes on empty input, so guard it here."""
        if not docs:
            return {"conflict": False, "versions": [], "latest": None}
        return self.conflict_detector.detect(docs)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_reliability: bool = True,
        rank_by: str = "reliability",
        candidate_k: Optional[int] = None,
    ) -> RetrievalResult:
        """
        Retrieve documents with reliability information.

        use_reliability: True  -> sort by reliability (ReliableRAG)
                         False -> keep FAISS order (Standard RAG baseline);
                                  documents are still annotated so outdated
                                  retrieval can be measured for the baseline.
        rank_by:         "reliability" (V1, recency) or "reliability_v2"
                         (similarity + recency + metadata quality).
                         Ties are broken by similarity, then FAISS rank.
        candidate_k:     over-fetch this many FAISS candidates before
                         re-ranking and truncating to top_k. Default None =
                         no over-fetch, so the retrieved SET equals plain
                         FAISS top-k and only the ORDER changes. Intended as
                         an ablation knob for Phase 4.
        """

        if rank_by not in RANKINGS:
            raise ValueError(f"rank_by must be one of {RANKINGS}, got {rank_by!r}")

        pool_size = max(candidate_k or top_k, top_k)
        docs = self._faiss_search(query, pool_size)

        if docs:
            # Both scores are always computed so evaluations can log either.
            self.reliability_scorer.score(
                docs, known_versions=self.version_catalog
            )
            self.reliability_scorer.score_v2(
                docs, known_versions=self.version_catalog
            )

            for doc in docs:
                meta = doc["metadata"]
                doc["is_versioned"] = self._is_versioned(meta.get("version"))

                if doc["is_versioned"]:
                    latest = self.latest_versions.get(meta.get("technology"))
                    doc["is_latest"] = meta.get("version") == latest
                else:
                    # Unversioned collection: nothing newer exists, so it can
                    # never be outdated. Metrics can exclude it via
                    # is_versioned.
                    doc["is_latest"] = True

        if use_reliability:
            score_key = (
                "reliability_score_v2"
                if rank_by == "reliability_v2"
                else "reliability_score"
            )
            docs.sort(
                key=lambda d: (-d[score_key], -d["similarity"], d["faiss_rank"])
            )

        docs = docs[:top_k]

        for position, doc in enumerate(docs, start=1):
            doc["rank"] = position

        # ConflictDetector / VersionFilter parse every version string and
        # raise on labels such as "google-genai", so give them versioned
        # documents only.
        versioned_docs = [d for d in docs if d["is_versioned"]]

        return RetrievalResult(
            query=query,
            documents=docs,
            conflict=self._detect_conflict(versioned_docs),
            warnings=self.version_filter.detect_outdated(versioned_docs),
            latest_versions=dict(self.latest_versions),
            ranking=rank_by,
            reliability_enabled=use_reliability,
        )

    def search(
        self,
        query: str,
        k: int = 5,
        use_reliability: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Backward-compatible API: returns a plain list of document dicts.
        Sorted by reliability by default; use_reliability=False restores the
        original FAISS ordering.
        """
        return self.retrieve(
            query, top_k=k, use_reliability=use_reliability
        ).documents