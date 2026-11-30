"""
benchmark_schema.py

Generic benchmark format for versioned-documentation retrieval.

Nothing in here is specific to FastAPI: technologies, versions and source
paths all come from the benchmark file and the vector-store metadata, so a new
documentation collection (Python docs, Google GenAI, ...) needs a new index and
new benchmark questions, not new code.

One benchmark entry
-------------------
{
  "id": "fastapi-001",                       # unique (auto-generated if absent)
  "question": "How do I declare a path parameter?",
  "technology": "Fastapi",                   # matches metadata, case-insensitive
  "topic": "path-parameters",
  "difficulty": "easy",                      # easy | medium | hard
  "version_sensitive": false,
  "expected_version": "latest",              # "latest" or an explicit version
  "relevant_sources": ["tutorial/path-params.md"],
  "version_notes": {"changed_in": "0.100.0", "summary": "..."}   # optional
}

* expected_version "latest" is resolved per technology at evaluation time.
* relevant_sources are VERSION-AGNOSTIC path suffixes (see source_matches).
* Unknown extra fields are kept in ``extra`` (e.g. a future reference_facts).

The old evaluator format (question + expected_version only) still loads.

Command line (no embedding model is loaded; only vector_db/metadata.pkl):

    python benchmark_schema.py list-sources                       # index overview
    python benchmark_schema.py list-sources --technology Fastapi --out sources.txt
    python benchmark_schema.py validate evaluation/benchmark_questions.json --strict
"""

import argparse
import json
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from packaging.version import InvalidVersion, Version

SCHEMA_VERSION = 1
LATEST = "latest"
DIFFICULTIES = ("easy", "medium", "hard")

DEFAULT_METADATA_PATH = "vector_db/metadata.pkl"
DEFAULT_BENCHMARK_PATH = "evaluation/benchmark_questions.json"


# ----------------------------------------------------------------------
# Normalisation and source matching (reused by metrics / evaluator)
# ----------------------------------------------------------------------
def normalize_tech(name: Optional[str]) -> str:
    """Technology names are compared case-insensitively."""
    return (name or "").strip().casefold()


def slash_path(path: str) -> str:
    """Forward slashes, no leading './' (original case kept, for display)."""
    p = str(path).replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p


def normalize_path(path: str) -> str:
    """Canonical form used for comparison: slash_path + casefold + trimmed."""
    return slash_path(path).casefold().strip("/")


def source_matches(doc_source: str, relevant_source: str) -> bool:
    """
    True when ``relevant_source`` is a path suffix of ``doc_source`` that
    starts at a directory boundary.

        doc:      ..\\datasets\\FASTAPI\\fastapi-0.110.3\\docs\\en\\docs\\tutorial\\path-params.md
        relevant: tutorial/path-params.md           -> True
        relevant: params.md                         -> False (not a boundary)
    """
    doc = normalize_path(doc_source)
    rel = normalize_path(relevant_source)

    if not rel:
        return False

    return doc == rel or doc.endswith("/" + rel)


def matching_sources(doc_source: str, relevant_sources: Iterable[str]) -> List[str]:
    """Return the relevant_sources entries that match ``doc_source``."""
    return [r for r in relevant_sources if source_matches(doc_source, r)]


def _parse_version(version: Any) -> Optional[Version]:
    try:
        return Version(version)
    except (InvalidVersion, TypeError):
        return None


# ----------------------------------------------------------------------
# Index of documentation pages (built from vector-store metadata)
# ----------------------------------------------------------------------
@dataclass
class _Page:
    display: str
    chunks: int = 0


class SourceIndex:
    """
    {technology -> {version -> {page path -> chunk count}}} built from the
    metadata stored next to the FAISS index. Independent of the retriever.
    """

    def __init__(self, metadata_items: Iterable[Mapping[str, Any]]):
        self._names: Dict[str, str] = {}
        self._pages: Dict[str, Dict[str, Dict[str, _Page]]] = {}

        for item in metadata_items:
            meta = item.get("metadata", item)
            tech, version, source = (
                meta.get("technology"),
                meta.get("version"),
                meta.get("source"),
            )

            if not tech or version is None or not source:
                continue

            key = normalize_tech(tech)
            self._names.setdefault(key, tech)

            pages = self._pages.setdefault(key, {}).setdefault(str(version), {})
            norm = normalize_path(source)

            if norm in pages:
                pages[norm].chunks += 1
            else:
                pages[norm] = _Page(display=slash_path(source), chunks=1)

    @classmethod
    def from_pickle(cls, path: str) -> "SourceIndex":
        with open(path, "rb") as f:
            return cls(pickle.load(f))

    # -- technologies / versions ---------------------------------------
    def technologies(self) -> List[str]:
        return sorted(self._names.values())

    def has_technology(self, technology: Optional[str]) -> bool:
        return normalize_tech(technology) in self._pages

    def versions(self, technology: str) -> List[str]:
        """Parseable versions newest-first, then unparseable labels A-Z."""
        found = self._pages.get(normalize_tech(technology), {})
        parsed, other = [], []

        for v in found:
            version = _parse_version(v)
            (parsed.append((version, v)) if version else other.append(v))

        return [v for _, v in sorted(parsed, reverse=True)] + sorted(other)

    def latest_version(self, technology: str) -> Optional[str]:
        """
        Newest parseable version. For an unversioned collection (a single,
        unparseable label such as 'google-genai') that label itself.
        """
        versions = self.versions(technology)
        parseable = [v for v in versions if _parse_version(v)]

        if parseable:
            return parseable[0]

        return versions[0] if len(versions) == 1 else None

    # -- pages ---------------------------------------------------------
    def page_list(self, technology: str, version: str) -> List[Tuple[str, int]]:
        pages = self._pages.get(normalize_tech(technology), {}).get(version, {})
        return sorted((p.display, p.chunks) for p in pages.values())

    def matching_pages(
        self, technology: str, version: str, relevant_source: str
    ) -> List[str]:
        """Pages of one technology+version matched by a relevant_source."""
        pages = self._pages.get(normalize_tech(technology), {}).get(version, {})
        return sorted(
            p.display for norm, p in pages.items() if source_matches(norm, relevant_source)
        )


# ----------------------------------------------------------------------
# Benchmark entries
# ----------------------------------------------------------------------
@dataclass
class BenchmarkQuestion:
    id: str
    question: str
    technology: Optional[str] = None
    topic: Optional[str] = None
    difficulty: Optional[str] = None
    version_sensitive: Any = False
    expected_version: str = LATEST
    relevant_sources: List[str] = field(default_factory=list)
    version_notes: Optional[Dict[str, Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    _KNOWN = (
        "id",
        "question",
        "technology",
        "topic",
        "difficulty",
        "version_sensitive",
        "expected_version",
        "relevant_sources",
        "version_notes",
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], position: int) -> "BenchmarkQuestion":
        """Tolerant parser: values are kept as given so validate() can judge them."""
        if not isinstance(data, Mapping) or not str(data.get("question", "")).strip():
            raise ValueError(f"benchmark entry #{position} has no 'question'")

        sources = data.get("relevant_sources") or []
        if isinstance(sources, str):
            sources = [sources]

        return cls(
            id=str(data.get("id") or f"q{position:03d}"),
            question=str(data["question"]),
            technology=data.get("technology"),
            topic=data.get("topic"),
            difficulty=data.get("difficulty"),
            version_sensitive=data.get("version_sensitive", False),
            expected_version=str(data.get("expected_version") or LATEST),
            relevant_sources=list(sources),
            version_notes=data.get("version_notes"),
            extra={k: v for k, v in data.items() if k not in cls._KNOWN},
        )

    def to_dict(self) -> Dict[str, Any]:
        out = {k: getattr(self, k) for k in self._KNOWN}
        out.update(self.extra)
        return out


@dataclass
class ValidationReport:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def format(self) -> str:
        lines = [f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)"]
        lines += [f"  ERROR   {e}" for e in self.errors]
        lines += [f"  WARNING {w}" for w in self.warnings]
        return "\n".join(lines)


class Benchmark:
    """A list of BenchmarkQuestion with loading, filtering and validation."""

    def __init__(
        self,
        questions: List[BenchmarkQuestion],
        schema_version: int = SCHEMA_VERSION,
        description: str = "",
    ):
        self.questions = questions
        self.schema_version = schema_version
        self.description = description

    # -- loading -------------------------------------------------------
    @classmethod
    def load(cls, path: str) -> "Benchmark":
        """
        Accepts either a JSON list of entries (legacy) or an object
        {"schema_version": 1, "description": "...", "questions": [...]}.
        """
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if isinstance(raw, list):
            entries, version, description = raw, SCHEMA_VERSION, ""
        elif isinstance(raw, dict) and isinstance(raw.get("questions"), list):
            entries = raw["questions"]
            version = raw.get("schema_version", SCHEMA_VERSION)
            description = raw.get("description", "")
        else:
            raise ValueError(
                "benchmark must be a JSON list or an object with a 'questions' list"
            )

        questions = [
            BenchmarkQuestion.from_dict(entry, i) for i, entry in enumerate(entries, 1)
        ]
        return cls(questions, version, description)

    # -- container behaviour -------------------------------------------
    def __len__(self) -> int:
        return len(self.questions)

    def __iter__(self) -> Iterator[BenchmarkQuestion]:
        return iter(self.questions)

    def __getitem__(self, index: int) -> BenchmarkQuestion:
        return self.questions[index]

    def filter(
        self,
        technology: Optional[str] = None,
        version_sensitive: Optional[bool] = None,
    ) -> "Benchmark":
        selected = [
            q
            for q in self.questions
            if (technology is None or normalize_tech(q.technology) == normalize_tech(technology))
            and (version_sensitive is None or q.version_sensitive is version_sensitive)
        ]
        return Benchmark(selected, self.schema_version, self.description)

    def summary(self) -> Dict[str, Any]:
        def count(attr: str) -> Dict[str, int]:
            out: Dict[str, int] = {}
            for q in self.questions:
                key = str(getattr(q, attr) or "(none)")
                out[key] = out.get(key, 0) + 1
            return dict(sorted(out.items()))

        total = len(self.questions)
        sensitive = sum(1 for q in self.questions if q.version_sensitive is True)

        return {
            "total": total,
            "version_sensitive": sensitive,
            "stable": total - sensitive,
            "version_sensitive_share": round(sensitive / total, 3) if total else 0.0,
            "by_technology": count("technology"),
            "by_difficulty": count("difficulty"),
            "by_topic": count("topic"),
        }

    # -- "latest" resolution -------------------------------------------
    def resolve_expected_version(
        self, question: BenchmarkQuestion, latest_versions: Mapping[str, str]
    ) -> Optional[str]:
        """
        Concrete expected version for a question.

        An explicit version is returned unchanged. "latest" is looked up in
        ``latest_versions`` ({technology: newest version}, e.g.
        VersionAwareRetriever.latest_versions). Returns None when the
        technology has no versions (unversioned collection), meaning version
        metrics do not apply to that question.
        """
        expected = question.expected_version.strip()

        if expected.casefold() != LATEST:
            return expected

        lookup = {normalize_tech(k): v for k, v in latest_versions.items()}
        tech = normalize_tech(question.technology)

        if tech:
            return lookup.get(tech)

        if len(lookup) == 1:
            return next(iter(lookup.values()))

        raise ValueError(
            f"[{question.id}] expected_version is 'latest' but the question has no "
            "technology and the index holds several"
        )

    # -- validation ----------------------------------------------------
    def validate(
        self,
        source_index: Optional[SourceIndex] = None,
        strict: bool = False,
        target_version_sensitive_share: float = 0.30,
        share_tolerance: float = 0.10,
    ) -> ValidationReport:
        """
        strict=True treats missing technology / topic / difficulty /
        relevant_sources as errors (use it for the final benchmark); otherwise
        they are warnings, so legacy files still pass.
        With a SourceIndex, sources and versions are also checked against the
        real index.
        """
        report = ValidationReport()
        missing = report.errors if strict else report.warnings
        seen_ids = set()

        for q in self.questions:
            tag = f"[{q.id}]"

            if q.id in seen_ids:
                report.errors.append(f"{tag} duplicate id")
            seen_ids.add(q.id)

            if not q.technology:
                missing.append(f"{tag} missing 'technology'")
            if not q.topic:
                missing.append(f"{tag} missing 'topic'")
            if not q.relevant_sources:
                missing.append(
                    f"{tag} no 'relevant_sources' (retrieval metrics need them)"
                )

            if q.difficulty is None:
                missing.append(f"{tag} missing 'difficulty'")
            elif q.difficulty not in DIFFICULTIES:
                report.errors.append(
                    f"{tag} difficulty {q.difficulty!r} not in {list(DIFFICULTIES)}"
                )

            if not isinstance(q.version_sensitive, bool):
                report.errors.append(
                    f"{tag} 'version_sensitive' must be true or false, got {q.version_sensitive!r}"
                )
            elif q.version_sensitive and not q.version_notes:
                report.warnings.append(
                    f"{tag} version-sensitive question has no 'version_notes'"
                )

            if any(not isinstance(s, str) or not normalize_path(s) for s in q.relevant_sources):
                report.errors.append(f"{tag} 'relevant_sources' must be non-empty strings")
                continue

            if source_index is not None:
                self._validate_against_index(q, source_index, report)

        total = len(self.questions)
        if total >= 10:
            share = sum(1 for q in self.questions if q.version_sensitive is True) / total
            if abs(share - target_version_sensitive_share) > share_tolerance:
                report.warnings.append(
                    f"version-sensitive share is {share:.0%} (target "
                    f"{target_version_sensitive_share:.0%} +/- {share_tolerance:.0%})"
                )

        return report

    @staticmethod
    def _validate_against_index(
        q: BenchmarkQuestion, index: SourceIndex, report: ValidationReport
    ) -> None:
        tag = f"[{q.id}]"

        if not q.technology:
            return  # already reported; cannot check sources without it

        if not index.has_technology(q.technology):
            report.errors.append(
                f"{tag} technology {q.technology!r} not in index "
                f"(available: {index.technologies()})"
            )
            return

        versions = index.versions(q.technology)
        expected = q.expected_version.strip()

        if expected.casefold() == LATEST:
            check_version = index.latest_version(q.technology)
        elif expected in versions:
            check_version = expected
        else:
            report.errors.append(
                f"{tag} expected_version {expected!r} not in index for "
                f"{q.technology} (available: {versions})"
            )
            return

        for source in q.relevant_sources:
            matches = index.matching_pages(q.technology, check_version, source)

            if not matches:
                report.errors.append(
                    f"{tag} relevant source {source!r} not found in "
                    f"{q.technology} {check_version}"
                )
                continue

            if len(matches) > 1:
                shown = ", ".join(matches[:3]) + (" ..." if len(matches) > 3 else "")
                report.warnings.append(
                    f"{tag} source {source!r} is ambiguous in {check_version} "
                    f"({len(matches)} files: {shown}); use a longer path suffix"
                )

            # A "stable" question should be answerable from every version.
            if q.version_sensitive is False and len(versions) > 1:
                absent = [v for v in versions if not index.matching_pages(q.technology, v, source)]
                if absent:
                    report.warnings.append(
                        f"{tag} stable question, but source {source!r} is missing "
                        f"in versions {absent}; is it really version-stable?"
                    )


# ----------------------------------------------------------------------
# Command line: curation helper + validator
# ----------------------------------------------------------------------
def _strip_common_dir_prefix(paths: List[str]) -> List[str]:
    """Drop the directory prefix shared by all paths (the dataset root)."""
    split = [p.split("/") for p in paths]
    if not split:
        return paths

    prefix_len = 0
    for parts in zip(*[s[:-1] for s in split]):
        if len(set(parts)) == 1:
            prefix_len += 1
        else:
            break

    return ["/".join(s[prefix_len:]) for s in split]


def _cmd_list_sources(args: argparse.Namespace) -> int:
    index = SourceIndex.from_pickle(args.metadata)

    if not args.technology:
        print("Index overview (technology: version -> pages)")
        for tech in index.technologies():
            for version in index.versions(tech):
                print(f"  {tech:<12} {version:<14} {len(index.page_list(tech, version))} pages")
        return 0

    if not index.has_technology(args.technology):
        print(f"Unknown technology {args.technology!r}. Available: {index.technologies()}")
        return 1

    version = args.version
    if version.casefold() == LATEST:
        version = index.latest_version(args.technology)

    pages = index.page_list(args.technology, version)
    if not pages:
        print(f"No pages for {args.technology} {version}. Versions: {index.versions(args.technology)}")
        return 1

    shown = _strip_common_dir_prefix([p for p, _ in pages])
    lines = [
        f"{rel}\t{chunks} chunks"
        for rel, (_, chunks) in zip(shown, pages)
        if not args.contains or args.contains.casefold() in rel.casefold()
    ]

    header = f"# {args.technology} {version}: {len(lines)} pages (any path suffix works as a relevant_source)"
    text = header + "\n" + "\n".join(lines) + "\n"

    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote {len(lines)} pages to {args.out}")
    else:
        sys.stdout.buffer.write(text.encode("utf-8", errors="replace"))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    benchmark = Benchmark.load(args.benchmark)

    index = None
    if Path(args.metadata).exists():
        index = SourceIndex.from_pickle(args.metadata)
    else:
        print(f"(metadata not found at {args.metadata}; skipping index checks)")

    report = benchmark.validate(source_index=index, strict=args.strict)

    print(json.dumps(benchmark.summary(), indent=2))
    print(report.format())
    return 0 if report.ok else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark schema tools")
    sub = parser.add_subparsers(dest="command", required=True)

    ls = sub.add_parser("list-sources", help="list documentation pages in the index")
    ls.add_argument("--technology")
    ls.add_argument("--version", default=LATEST)
    ls.add_argument("--contains", help="only pages whose path contains this text")
    ls.add_argument("--metadata", default=DEFAULT_METADATA_PATH)
    ls.add_argument("--out", help="write to a UTF-8 file instead of stdout")
    ls.set_defaults(func=_cmd_list_sources)

    val = sub.add_parser("validate", help="validate a benchmark file")
    val.add_argument("benchmark", nargs="?", default=DEFAULT_BENCHMARK_PATH)
    val.add_argument("--metadata", default=DEFAULT_METADATA_PATH)
    val.add_argument("--strict", action="store_true")
    val.set_defaults(func=_cmd_validate)

    args = parser.parse_args(argv)

    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(
            f"File not found: {exc.filename}\n"
            "Run from the backend/ folder, or pass --metadata <path to metadata.pkl>."
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())