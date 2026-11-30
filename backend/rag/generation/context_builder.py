"""
context_builder.py

Builds the documentation context that is sent to the LLM.

Backward compatibility
----------------------
``build_context(documents)`` produces exactly the same text as before.
Reliability and version information is only added when the caller passes
``include_reliability=True``.

The builder is deliberately independent of the retrieval package: the
optional ``retrieval`` argument is duck-typed. A ``RetrievalResult`` or any
dict exposing "conflict", "latest_versions" and "documents" works.
"""

from typing import Any, Dict, List, Optional


class ContextBuilder:
    """
    Builds clean context from retrieved documents
    for the LLM.
    """

    def __init__(self):
        pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _field(retrieval: Any, key: str, default: Any = None) -> Any:
        """Read ``key`` from a dict-like or attribute-style retrieval object."""
        if retrieval is None:
            return default

        if hasattr(retrieval, "get"):
            value = retrieval.get(key, default)
        else:
            value = getattr(retrieval, key, default)

        return default if value is None else value

    def _issues(
        self,
        documents: List[Dict[str, Any]],
        retrieval: Any,
    ) -> List[str]:
        """Collect version problems worth warning the LLM / user about."""
        issues: List[str] = []

        conflict = self._field(retrieval, "conflict", {}) or {}
        versions = conflict.get("versions", [])

        if conflict.get("conflict"):
            issues.append(
                "The retrieved documentation spans multiple versions "
                f"({', '.join(versions)}). When versions disagree, prefer "
                f"the latest version ({conflict.get('latest')})."
            )

        # Only meaningful when documents carry the is_latest annotation.
        annotated = [d for d in documents if "is_latest" in d]
        if annotated and not any(d["is_latest"] for d in annotated):
            issues.append(
                "None of the retrieved documentation comes from the latest "
                "version. The answer may be outdated."
            )

        return issues

    def _build_header(
        self,
        documents: List[Dict[str, Any]],
        retrieval: Any,
    ) -> str:
        """Short version summary placed before the documentation sections."""
        lines: List[str] = []

        latest_versions = self._field(retrieval, "latest_versions", {}) or {}
        conflict = self._field(retrieval, "conflict", {}) or {}

        if latest_versions:
            for tech, ver in latest_versions.items():
                lines.append(f"Latest available version ({tech}): {ver}")
        elif conflict.get("latest"):
            lines.append(f"Latest retrieved version: {conflict['latest']}")

        for issue in self._issues(documents, retrieval):
            lines.append(f"WARNING: {issue}")

        if any("reliability_score" in d for d in documents):
            lines.append(
                "Reliability scores range from 0.00 (oldest version) "
                "to 1.00 (newest version)."
            )

        if not lines:
            return ""

        return (
            "VERSION INFORMATION\n"
            + "\n".join(lines)
            + "\n\n--------------------------------\n"
        )

    @staticmethod
    def _reliability_block(
        doc: Dict[str, Any],
        technology: str,
        latest_versions: Dict[str, str],
    ) -> str:
        """Per-document reliability lines (empty string if unavailable)."""
        parts: List[str] = []

        if "reliability_score" in doc:
            parts.append(
                f"Reliability Score:\n{float(doc['reliability_score']):.2f}"
            )

        if "is_latest" in doc:
            if doc["is_latest"]:
                status = "Latest version"
            else:
                latest = latest_versions.get(technology)
                status = (
                    f"Older version (latest is {latest})"
                    if latest
                    else "Older version"
                )
            parts.append(f"Version Status:\n{status}")

        if not parts:
            return ""

        # Leading newline keeps the blank line between "Source" and the rest.
        return "\n" + "\n\n".join(parts)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build_context(
        self,
        documents,
        retrieval: Any = None,
        include_reliability: bool = False,
    ):
        """
        Build the LLM context.

        documents:           list of retrieved document dicts.
        retrieval:           optional RetrievalResult (or dict) supplying
                             conflict info and corpus-latest versions.
        include_reliability: False -> original output, unchanged.
                             True  -> adds version header and per-document
                                      reliability lines.
        """

        context_parts = []

        seen = set()

        latest_versions: Dict[str, str] = (
            self._field(retrieval, "latest_versions", {}) or {}
        )

        for doc in documents:

            text = doc["text"]

            metadata = doc["metadata"]

            source = metadata.get(
                "source",
                "unknown"
            )

            version = metadata.get(
                "version",
                "unknown"
            )

            technology = metadata.get(
                "technology",
                "unknown"
            )

            # avoid duplicate chunks
            if text in seen:
                continue

            seen.add(text)

            # Empty unless reliability output was requested; with an empty
            # block the section below is identical to the original format.
            extra = (
                self._reliability_block(doc, technology, latest_versions)
                if include_reliability
                else ""
            )

            section = f"""
Technology:
{technology}

Version:
{version}

Source:
{source}
{extra}

Documentation:
{text}

--------------------------------
"""

            context_parts.append(section)

        context = "\n".join(context_parts)

        if include_reliability:
            context = self._build_header(documents, retrieval) + context

        return context

    def build(self, documents, **kwargs):
        """
        Alias of build_context(). evaluator.py calls ``builder.build(...)``.
        """
        return self.build_context(documents, **kwargs)

    def build_warning(self, retrieval: Any) -> Optional[str]:
        """
        Return a single warning string for AnswerGenerator.generate(...,
        warning=...), or None when there is nothing to warn about.
        """
        if retrieval is None:
            return None

        documents = self._field(retrieval, "documents", []) or []
        issues = self._issues(documents, retrieval)

        return " ".join(issues) if issues else None