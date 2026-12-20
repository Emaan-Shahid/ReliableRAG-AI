from __future__ import annotations

from typing import Iterable, List

from packaging.version import InvalidVersion, Version

from agents.state import AgentState, RetrievedDoc


class CitationGenerator:
    """Formats sources. Numbering matches the [n] labels given to Gemini."""

    @staticmethod
    def short_source(source: str) -> str:
        """..\\datasets\\...\\docs\\advanced\\x.md  ->  docs/advanced/x.md"""
        return "/".join(source.replace("\\", "/").split("/")[-3:])

    @staticmethod
    def sorted_versions(versions: Iterable[str]) -> List[str]:
        """Unique versions, newest first (semantic order, not text order)."""
        unique = set(versions)

        def key(v: str):
            try:
                return (1, Version(v))
            except InvalidVersion:
                return (0, Version("0"))

        return sorted(unique, key=key, reverse=True)

    @staticmethod
    def build_context(docs: List[RetrievedDoc]) -> str:
        blocks = []
        for i, d in enumerate(docs, start=1):
            header = f"[{i}] Source: {CitationGenerator.short_source(d.source)}"
            if d.technology:
                header += f" | {d.technology}"
            if d.version:
                header += f" | version {d.version}"
            blocks.append(f"{header}\n{d.content}")
        return "\n\n".join(blocks)

    @staticmethod
    def build(docs: List[RetrievedDoc]) -> List[str]:
        lines = []
        for i, d in enumerate(docs, start=1):
            tech = f"{d.technology} " if d.technology else ""
            ver = f"v{d.version}" if d.version else "unversioned"
            if d.is_versioned:
                status = "latest" if d.is_latest else "OUTDATED"
            else:
                status = "n/a"

            also_versions = CitationGenerator.sorted_versions(d.also_in_versions)
            also = f", also in {', '.join(also_versions)}" if also_versions else ""

            lines.append(
                f"[{i}] {CitationGenerator.short_source(d.source)} - {tech}{ver} "
                f"({status}{also}), similarity {d.similarity:.2f}, "
                f"reliability {d.reliability:.2f}"
            )
        return lines

    @staticmethod
    def report(state: AgentState) -> str:
        v = state.verification
        conflict_text = (
            "YES - " + ", ".join(v.get("versions", [])) if v.get("conflict") else "no"
        )
        out = [
            "=== RELIABILITY REPORT ===",
            f"Overall reliability : {state.reliability_score} ({state.reliability_label})",
            f"Mode                : {state.mode}",
            f"Version conflict    : {conflict_text}",
            f"Outdated sources    : {len(v.get('outdated_sources', []))}",
            f"Duplicates collapsed: {state.duplicates_collapsed} (identical chunk in older versions)",
        ]
        if v.get("version_warning"):
            out.append(f"Warning             : {v['version_warning']}")
        out.append("Sources:")
        out.extend(f"  {c}" for c in state.citations)
        return "\n".join(out)