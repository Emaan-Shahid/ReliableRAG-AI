"""
find_changed_pages.py

Finds documentation pages whose INDEXED TEXT differs between two versions, so
version-sensitive benchmark questions can be chosen from real differences
instead of memory of release notes.

Why this exists: many documentation pages pull their code examples from
separate source files through include directives such as
    {!> ../../../docs_src/.../tutorial004.py!}
If those code files are not indexed, a change that lives only in the code
(e.g. regex= -> pattern=) is invisible to retrieval. This script ignores the
include-directive lines and reports pages whose PROSE changed.

Reads vector_db/metadata.pkl directly (no embedding model is loaded).
Run from backend/:

    python evaluation/find_changed_pages.py --technology Fastapi
    python evaluation/find_changed_pages.py --technology Fastapi --old 0.100.0 --new 0.110.3 --out changed_pages.txt
    python evaluation/find_changed_pages.py --technology Fastapi --contains tutorial --top 15
"""

import argparse
import difflib
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from packaging.version import InvalidVersion, Version

DEFAULT_METADATA_PATH = "vector_db/metadata.pkl"


def _slash(path: str) -> str:
    return str(path).replace("\\", "/").strip()


def page_key(source: str, version: str) -> str:
    """
    Version-independent page path: everything after the path component that
    contains the version (e.g. 'fastapi-0.110.3'). Falls back to the full path.
    """
    parts = _slash(source).split("/")
    pattern = re.compile(rf"(?<![\d.]){re.escape(version)}(?!\d|\.\d)")

    for i, part in enumerate(parts):
        if pattern.search(part):
            return "/".join(parts[i + 1:]).casefold()

    return "/".join(parts).casefold()


def is_code_reference(line: str) -> bool:
    """Include directives and code-fence markers carry no prose."""
    s = line.strip()
    return "docs_src" in s or s.startswith("{!") or s.startswith("```")


def load_pages(
    metadata_path: str, technology: str
) -> Dict[str, Dict[str, List[str]]]:
    """{version: {page key: [text lines in stored chunk order]}}"""
    with open(metadata_path, "rb") as f:
        items = pickle.load(f)

    pages: Dict[str, Dict[str, List[str]]] = {}

    for item in items:
        meta = item["metadata"]
        if str(meta.get("technology", "")).casefold() != technology.casefold():
            continue

        version = str(meta["version"])
        key = page_key(meta.get("source", ""), version)
        lines = [ln.strip() for ln in item["text"].splitlines() if ln.strip()]
        pages.setdefault(version, {}).setdefault(key, []).extend(lines)

    return pages


def parseable_versions(pages: Dict[str, Dict[str, List[str]]]) -> List[str]:
    found = []
    for v in pages:
        try:
            found.append((Version(v), v))
        except InvalidVersion:
            continue
    return [v for _, v in sorted(found)]


def compare_pages(
    old_pages: Dict[str, List[str]], new_pages: Dict[str, List[str]]
) -> Tuple[List[dict], List[str], List[str]]:
    """Returns (changed pages, pages only in new, pages only in old)."""
    changed = []

    for key in sorted(set(old_pages) & set(new_pages)):
        old_prose = [ln for ln in old_pages[key] if not is_code_reference(ln)]
        new_prose = [ln for ln in new_pages[key] if not is_code_reference(ln)]

        if old_prose == new_prose:
            continue

        matcher = difflib.SequenceMatcher(None, old_prose, new_prose, autojunk=False)
        removed, added = [], []

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag in ("replace", "delete"):
                removed += old_prose[i1:i2]
            if tag in ("replace", "insert"):
                added += new_prose[j1:j2]

        changed.append(
            {
                "page": key,
                "similarity": matcher.ratio(),
                "removed": removed,
                "added": added,
            }
        )

    changed.sort(key=lambda c: c["similarity"])
    only_new = sorted(set(new_pages) - set(old_pages))
    only_old = sorted(set(old_pages) - set(new_pages))
    return changed, only_new, only_old


def _clip(line: str, width: int = 110) -> str:
    return line if len(line) <= width else line[: width - 3] + "..."


def build_report(
    technology: str,
    old: str,
    new: str,
    changed: List[dict],
    only_new: List[str],
    only_old: List[str],
    total_common: int,
    top: int,
    contains: Optional[str],
    samples: int = 2,
) -> str:
    if contains:
        changed = [c for c in changed if contains.casefold() in c["page"]]
        only_new = [p for p in only_new if contains.casefold() in p]
        only_old = [p for p in only_old if contains.casefold() in p]

    out = [
        f"# {technology}: prose changes {old} -> {new}",
        f"# {len(changed)} of {total_common} shared pages have changed prose "
        "(code-include lines ignored)",
        "# similarity 1.00 = identical prose; lower = more different",
        "",
    ]

    for c in changed[:top]:
        out.append(
            f"{c['similarity']:.2f}  {c['page']}   "
            f"(+{len(c['added'])} added / -{len(c['removed'])} removed lines)"
        )
        for line in c["removed"][:samples]:
            out.append(f"      - {_clip(line)}")
        for line in c["added"][:samples]:
            out.append(f"      + {_clip(line)}")

    if len(changed) > top:
        out.append(f"... {len(changed) - top} more (use --top to see them)")

    out += ["", f"## Pages only in {new} ({len(only_new)})"]
    out += [f"  {p}" for p in only_new[:top]]
    out += ["", f"## Pages only in {old} ({len(only_old)})"]
    out += [f"  {p}" for p in only_old[:top]]

    return "\n".join(out) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Find pages with changed prose between versions")
    parser.add_argument("--technology", required=True)
    parser.add_argument("--old", help="older version (default: oldest indexed)")
    parser.add_argument("--new", help="newer version (default: newest indexed)")
    parser.add_argument("--contains", help="only pages whose path contains this text")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--metadata", default=DEFAULT_METADATA_PATH)
    parser.add_argument("--out", help="write the report to a UTF-8 file")
    args = parser.parse_args(argv)

    try:
        pages = load_pages(args.metadata, args.technology)
    except FileNotFoundError as exc:
        print(f"File not found: {exc.filename}\nRun from backend/ or pass --metadata.")
        return 1

    versions = parseable_versions(pages)
    if len(versions) < 2:
        print(f"Need at least two versions of {args.technology}; found {versions}")
        return 1

    old, new = args.old or versions[0], args.new or versions[-1]
    for v in (old, new):
        if v not in pages:
            print(f"Version {v!r} not found. Available: {versions}")
            return 1

    changed, only_new, only_old = compare_pages(pages[old], pages[new])
    total_common = len(set(pages[old]) & set(pages[new]))
    report = build_report(
        args.technology, old, new, changed, only_new, only_old,
        total_common, args.top, args.contains,
    )

    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"Wrote report to {args.out}")
    else:
        sys.stdout.buffer.write(report.encode("utf-8", errors="replace"))
    return 0


if __name__ == "__main__":
    sys.exit(main())