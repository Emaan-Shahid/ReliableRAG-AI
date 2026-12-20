from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Dict, List, Tuple

from agents.base_agent import BaseAgent
from agents.state import AgentState, RetrievedDoc

# Each chunk can appear once per indexed version, so over-fetch before de-duplicating.
POOL_MULTIPLIER = 6

# An older chunk is a duplicate if >= 80% of its text already exists in the
# latest version of the same file (chunk boundaries can shift between versions).
CONTAINMENT_THRESHOLD = 0.8

# A page "changed" if less than 85% of an older version's text still appears
# in the latest version.
CHANGE_THRESHOLD = 0.85
MIN_SHINGLES = 80          # ignore tiny files, the ratio is meaningless there


def _shingles(text: str, n: int = 4) -> set:
    """Set of word n-grams, used to measure text overlap."""
    words = text.split()
    if not words:
        return set()
    return {tuple(words[i:i + n]) for i in range(max(len(words) - n + 1, 1))}


class RetrievalAgent(BaseAgent):
    """
    Calls VersionAwareRetriever.retrieve(), collapses duplicate chunks that
    appear in several versions, recomputes conflict + warnings, and flags
    pages whose content changed since older versions.
    """

    name = "RetrievalAgent"

    def __init__(
        self,
        retriever: Any,
        rank_by: str = "reliability_v2",
        pool_multiplier: int = POOL_MULTIPLIER,
    ) -> None:
        self.retriever = retriever
        self.rank_by = rank_by
        self.pool_multiplier = pool_multiplier

        # {(technology, file-without-version, version): word 4-grams of the whole file}
        self._file_shingles: Dict[Tuple[Any, str, str], set] = defaultdict(set)
        # {(technology, file-without-version): {versions that contain this file}}
        self._versions_by_file: Dict[Tuple[Any, str], set] = defaultdict(set)

        for item in retriever.metadata:
            meta = item["metadata"]
            if meta.get("version") is None:
                continue
            tech = meta.get("technology")
            norm = self._norm_source(meta)
            version = str(meta["version"])
            self._file_shingles[(tech, norm, version)] |= _shingles(item.get("text", ""))
            self._versions_by_file[(tech, norm)].add(version)

    # ---------------------------------------------------------------- run
    def run(self, state: AgentState) -> AgentState:
        top_k = state.top_k * (2 if state.retries > 0 else 1)

        result = self.retriever.retrieve(
            state.query,
            top_k=top_k * self.pool_multiplier,
            use_reliability=True,
            rank_by=self.rank_by,
        )

        kept, also_in, collapsed = self._collapse_duplicates(list(result.documents))
        kept = kept[:top_k]

        # Recompute conflict/warnings on the final set only.
        versioned = [d for d in kept if d.get("is_versioned")]
        if versioned:
            state.conflict = self.retriever.conflict_detector.detect(versioned)
            state.warnings = self.retriever.version_filter.detect_outdated(versioned)
        else:
            state.conflict = {"conflict": False, "versions": [], "latest": None}
            state.warnings = []

        state.documents = [self._to_doc(d, also_in.get(id(d), [])) for d in kept]
        state.latest_versions = result.latest_versions
        state.duplicates_collapsed = collapsed
        state.changes = self._detect_changes(kept)

        state.log(
            self.name,
            "retrieved",
            f"{len(state.documents)} distinct docs (top_k={top_k}, "
            f"{collapsed} cross-version duplicates collapsed), "
            f"conflict={state.conflict.get('conflict')}, "
            f"pages_changed={len(state.changes)}",
        )
        return state

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _source_of(meta: Dict[str, Any]) -> str:
        return str(
            meta.get("source") or meta.get("file") or meta.get("filename")
            or meta.get("title") or "unknown"
        )

    @staticmethod
    def _norm_source(meta: Dict[str, Any]) -> str:
        """Source path with the version string removed, so the same file
        in different versions gets the same key."""
        source = RetrievalAgent._source_of(meta)
        version = meta.get("version")
        return source.replace(str(version), "") if version else source

    def _key(self, d: Dict[str, Any]) -> Tuple[str, str, str]:
        """Same technology + same file (version removed) + same text = same chunk."""
        meta = d.get("metadata", {})
        text = " ".join(d.get("text", "").split())
        return (
            str(meta.get("technology")),
            self._norm_source(meta),
            hashlib.md5(text.encode("utf-8")).hexdigest(),
        )

    def _detect_changes(self, kept: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        For every retrieved page that is the LATEST version, compare the whole
        file with its older versions. If less than CHANGE_THRESHOLD of an older
        version's text still appears in the latest one, the page changed.
        """
        changes: List[Dict[str, Any]] = []
        seen = set()

        for d in kept:
            meta = d["metadata"]
            tech, version = meta.get("technology"), meta.get("version")
            latest = self.retriever.latest_versions.get(tech)
            if version is None or latest is None or str(version) != str(latest):
                continue

            norm = self._norm_source(meta)
            if (tech, norm) in seen:
                continue
            seen.add((tech, norm))

            newest = self._file_shingles.get((tech, norm, str(latest)), set())
            if not newest:
                continue

            worst = None   # (older_version, unchanged_ratio) with the lowest ratio
            for older in self._versions_by_file.get((tech, norm), set()):
                if older == str(latest):
                    continue
                old = self._file_shingles.get((tech, norm, older), set())
                if len(old) < MIN_SHINGLES:
                    continue
                ratio = len(old & newest) / len(old)
                if worst is None or ratio < worst[1]:
                    worst = (older, ratio)

            if worst and worst[1] < CHANGE_THRESHOLD:
                changes.append(
                    {
                        "source": self._source_of(meta),
                        "technology": tech,
                        "latest": str(latest),
                        "compared_with": worst[0],
                        "unchanged_pct": round(worst[1] * 100),
                    }
                )
        return changes

    def _collapse_duplicates(self, docs: List[Dict[str, Any]]):
        """
        `docs` arrive sorted best-first.

        Pass 1: identical text across versions -> keep the best copy.
        Pass 2: an older chunk whose text already lives in the latest version
                of the same file (shifted chunk boundaries) -> also a duplicate.
        Chunks with genuinely different text stay.
        """
        # ---- pass 1: exact duplicates
        groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for d in docs:
            groups.setdefault(self._key(d), []).append(d)

        kept: List[Dict[str, Any]] = []
        also_in: Dict[int, List[str]] = {}
        for members in groups.values():
            best = members[0]
            kept.append(best)
            also_in[id(best)] = [
                str(m["metadata"]["version"])
                for m in members[1:]
                if m["metadata"].get("version") is not None
            ]

        # ---- pass 2: near duplicates (content contained in the latest version)
        final: List[Dict[str, Any]] = []
        for d in kept:
            meta = d["metadata"]
            latest = self.retriever.latest_versions.get(meta.get("technology"))
            version = meta.get("version")

            if version is None or latest is None or str(version) == str(latest):
                final.append(d)
                continue

            mine = _shingles(d.get("text", ""))
            theirs = self._file_shingles.get(
                (meta.get("technology"), self._norm_source(meta), str(latest)), set()
            )
            contained = len(mine & theirs) / len(mine) if mine else 0.0

            twin = next(
                (
                    k for k in kept
                    if k is not d
                    and k["metadata"].get("technology") == meta.get("technology")
                    and self._norm_source(k["metadata"]) == self._norm_source(meta)
                    and str(k["metadata"].get("version")) == str(latest)
                ),
                None,
            )

            if contained >= CONTAINMENT_THRESHOLD and twin is not None:
                also_in.setdefault(id(twin), []).append(str(version))
                also_in[id(twin)].extend(also_in.get(id(d), []))
            else:
                final.append(d)

        return final, also_in, len(docs) - len(final)

    def _to_doc(self, d: Dict[str, Any], also_in: List[str]) -> RetrievedDoc:
        meta = d.get("metadata", {})
        return RetrievedDoc(
            content=d.get("text", ""),
            source=self._source_of(meta),
            technology=meta.get("technology"),
            version=str(meta["version"]) if meta.get("version") is not None else None,
            similarity=float(d.get("similarity", 0.0)),
            reliability=float(d.get("reliability_score_v2", d.get("reliability_score", 0.0))),
            is_versioned=bool(d.get("is_versioned", False)),
            is_latest=bool(d.get("is_latest", True)),
            also_in_versions=also_in,
            metadata=meta,
        )