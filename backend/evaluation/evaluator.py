"""
evaluator.py

Evaluation pipeline for ReliableRAG.

Runs every benchmark question through one or more retrieval "systems" and
writes per-question results, aggregate tables and the run configuration.

Systems
-------
  standard     plain FAISS order, plain context          (Standard RAG baseline)
  reliable     reliability-sorted, version-aware context (ReliableRAG)
  reliable_v2  like reliable, ranked by the V2 combined score
  reliable_wide  like reliable, but re-ranks the FAISS top-20 (reduces outdated chunks)

Run from the backend/ folder:

    python -m evaluation.evaluator                          # retrieval only, no API calls
    python -m evaluation.evaluator --generate --sleep 4     # also call Gemini
    python -m evaluation.evaluator --systems standard reliable reliable_v2 --top-k 5

Backward compatibility: Evaluator().evaluate(benchmark_file, output_csv) still
works. It runs ReliableRAG WITH generation, as the old evaluator did, and the
old columns (question, expected_version, retrieved_version, correct, answer)
are still present in results.csv.
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence

# Make "rag" and "evaluation" importable however this file is launched.
_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from evaluation import metrics as M  # noqa: E402
from evaluation.benchmark_schema import (  # noqa: E402
    Benchmark,
    BenchmarkQuestion,
    SourceIndex,
    slash_path,
    source_matches,
)

# name -> how the retriever / context builder are used
SYSTEMS: Dict[str, Dict[str, Any]] = {
    "standard": {"use_reliability": False, "rank_by": "reliability", "rich_context": False},
    "reliable": {"use_reliability": True, "rank_by": "reliability", "rich_context": True},
    "reliable_v2": {"use_reliability": True, "rank_by": "reliability_v2", "rich_context": True},
    # Re-ranks a wider FAISS pool (top-20) before cutting to K. Needed to REDUCE
    # outdated chunks: "reliable" only reorders the same K chunks, so set-based
    # metrics (Precision@K, Outdated Retrieval Rate) cannot differ from standard.
    "reliable_wide": {"use_reliability": True, "rank_by": "reliability", "rich_context": True,
                      "candidate_k": 20},
}

# Version-aware (strict) = page match AND expected version.
RETRIEVAL_METRICS = [
    "version_accuracy",
    "retrieval_accuracy",
    "precision_at_k",
    "recall_at_k",
    "mrr",
    "ndcg_at_k",
    "outdated_rate",
    "top1_outdated",
]
# Topical = page match, any version (separates "right page" from "right version").
TOPICAL_METRICS = [
    "retrieval_accuracy_src",
    "precision_at_k_src",
    "recall_at_k_src",
    "mrr_src",
    "ndcg_at_k_src",
]
GENERATION_METRICS = [
    "citation_given",
    "citation_accuracy",
    "hallucination",
    "cites_expected_version",
]

LABELS = {
    "version_accuracy": "Version Accuracy (top-1)",
    "retrieval_accuracy": "Retrieval Accuracy (Hit@K)",
    "precision_at_k": "Precision@K",
    "recall_at_k": "Recall@K",
    "mrr": "MRR",
    "ndcg_at_k": "nDCG@K",
    "outdated_rate": "Outdated Retrieval Rate",
    "top1_outdated": "Top-1 Outdated Rate",
    "retrieval_accuracy_src": "Hit@K (topical)",
    "precision_at_k_src": "Precision@K (topical)",
    "recall_at_k_src": "Recall@K (topical)",
    "mrr_src": "MRR (topical)",
    "ndcg_at_k_src": "nDCG@K (topical)",
    "citation_given": "Answers citing a version/file",
    "citation_accuracy": "Citation Accuracy",
    "hallucination": "Hallucination Rate (citation proxy)",
    "cites_expected_version": "Answers citing expected version",
}


def _short_source(source: str, parts: int = 4) -> str:
    """Last few path components, forward slashes (keeps CSV cells readable)."""
    return "/".join(slash_path(source).split("/")[-parts:])


class Evaluator:
    """
    Dependencies are injectable (handy for tests) and created lazily, so a
    retrieval-only run never needs a Gemini API key.
    """

    def __init__(self, retriever=None, builder=None, generator=None, top_k: int = 5):
        self._retriever = retriever
        self._builder = builder
        self._generator = generator
        self.top_k = top_k

    # -- lazy components -------------------------------------------------
    @property
    def retriever(self):
        if self._retriever is None:
            from rag.retrieval.version_aware_retriever import VersionAwareRetriever

            self._retriever = VersionAwareRetriever()
        return self._retriever

    @property
    def builder(self):
        if self._builder is None:
            from rag.generation.context_builder import ContextBuilder

            self._builder = ContextBuilder()
        return self._builder

    @property
    def generator(self):
        if self._generator is None:
            from rag.generation.answer_generator import AnswerGenerator

            self._generator = AnswerGenerator()
        return self._generator

    # -- legacy API ------------------------------------------------------
    def evaluate(self, benchmark_file: str, output_csv: str = "evaluation/results.csv"):
        """Original entry point: ReliableRAG with answer generation."""
        return self.run(
            benchmark_file,
            systems=("reliable",),
            generate=True,
            output_csv=output_csv,
        )

    # -- main entry point ------------------------------------------------
    def run(
        self,
        benchmark_file: str,
        systems: Sequence[str] = ("standard", "reliable"),
        top_k: Optional[int] = None,
        generate: bool = False,
        output_csv: str = "evaluation/results.csv",
        sleep_seconds: float = 0.0,
        limit: Optional[int] = None,
        validate: bool = True,
    ) -> Dict[str, Any]:
        unknown = [s for s in systems if s not in SYSTEMS]
        if unknown:
            raise ValueError(f"unknown system(s) {unknown}; choose from {list(SYSTEMS)}")

        k = top_k or self.top_k
        benchmark = Benchmark.load(benchmark_file)
        if limit:
            benchmark = Benchmark(benchmark.questions[:limit], benchmark.schema_version)

        retriever = self.retriever

        if validate:
            report = benchmark.validate(source_index=SourceIndex(retriever.metadata))
            if report.warnings or report.errors:
                print(report.format())
            if report.errors:
                raise ValueError(
                    "Benchmark has errors; fix them first "
                    "(python evaluation/benchmark_schema.py validate --strict)."
                )

        latest_versions = dict(retriever.latest_versions)
        known_versions = {v for vs in retriever.version_catalog.values() for v in vs}
        known_names = {
            PurePosixPath(slash_path(item["metadata"].get("source", ""))).name.casefold()
            for item in retriever.metadata
        } - {"", "index.md"}  # 'index.md' is too generic to count as a citation

        rows: List[Dict[str, Any]] = []

        for number, q in enumerate(benchmark, start=1):
            expected = benchmark.resolve_expected_version(q, latest_versions)
            print(f"[{number}/{len(benchmark)}] {q.id}: {q.question}")

            for system in systems:
                rows.append(
                    self._evaluate_one(
                        q, system, k, expected, generate,
                        known_versions, known_names, sleep_seconds,
                    )
                )

        summary = self._summarise(rows, systems, generate)
        self._write_outputs(rows, summary, systems, generate, output_csv, benchmark, k, retriever)

        print("\nEvaluation completed.")
        return {"rows": rows, "summary": summary}

    # -- one question x one system ---------------------------------------
    def _evaluate_one(
        self,
        q: BenchmarkQuestion,
        system: str,
        k: int,
        expected: Optional[str],
        generate: bool,
        known_versions,
        known_names,
        sleep_seconds: float,
    ) -> Dict[str, Any]:
        cfg = SYSTEMS[system]

        result = self.retriever.retrieve(
            q.question,
            top_k=k,
            use_reliability=cfg["use_reliability"],
            rank_by=cfg["rank_by"],
            candidate_k=cfg.get("candidate_k"),
        )
        docs = result.documents

        versions = [d["metadata"]["version"] for d in docs]
        sources = [d["metadata"].get("source", "") for d in docs]

        # Which relevant_sources does each retrieved chunk match?
        matches = [
            {i for i, rel in enumerate(q.relevant_sources) if source_matches(src, rel)}
            for src in sources
        ]
        n_rel = len(q.relevant_sources)

        # Strict: must also come from the expected version (None = no constraint).
        strict_ok = [expected is None or v == expected for v in versions]
        topical_ok = [True] * len(docs)

        def ranking(prefix_ok: Sequence[bool]) -> Dict[str, Optional[float]]:
            rel = M.chunk_relevance(matches, prefix_ok)
            gains = M.page_gains(matches, prefix_ok)
            has_truth = n_rel > 0
            return {
                "retrieval_accuracy": M.hit_at_k(rel, k) if has_truth else None,
                "precision_at_k": M.precision_at_k(rel, k) if has_truth else None,
                "recall_at_k": M.recall_at_k(matches, prefix_ok, n_rel, k),
                "mrr": M.reciprocal_rank(rel, k) if has_truth else None,
                "ndcg_at_k": M.ndcg_at_k(gains, n_rel, k),
            }

        strict = ranking(strict_ok)
        topical = {f"{name}_src": value for name, value in ranking(topical_ok).items()}

        is_latest = [bool(d.get("is_latest", False)) for d in docs]
        is_versioned = [bool(d.get("is_versioned", True)) for d in docs]
        acc = M.version_accuracy(versions, expected)

        row: Dict[str, Any] = {
            "id": q.id,
            "system": system,
            "question": q.question,
            "technology": q.technology,
            "topic": q.topic,
            "difficulty": q.difficulty,
            "version_sensitive": q.version_sensitive,
            "expected_version": expected if expected is not None else q.expected_version,
            "retrieved_version": versions[0] if versions else "",  # legacy column
            "correct": "" if acc is None else bool(acc),           # legacy column
            "retrieved_versions": ";".join(versions),
            "retrieved_sources": ";".join(_short_source(s) for s in sources),
            "conflict": result.conflict["conflict"],
            "version_accuracy": acc,
            **strict,
            **topical,
            "outdated_rate": M.outdated_rate(is_latest, is_versioned),
            "top1_outdated": M.top1_outdated(is_latest, is_versioned),
            "answer": "",
        }
        for name in GENERATION_METRICS:
            row[name] = None

        if generate:
            answer = self._generate(q.question, result, cfg["rich_context"], sleep_seconds)
            row["answer"] = answer
            row.update(
                M.citation_metrics(
                    answer,
                    retrieved_versions=versions,
                    retrieved_names=[PurePosixPath(slash_path(s)).name for s in sources],
                    known_versions=known_versions,
                    known_names=known_names,
                    expected_version=expected,
                )
            )

        return row

    def _generate(self, question: str, result, rich_context: bool, sleep_seconds: float) -> str:
        """Build the context and call the LLM (one retry; never aborts the run)."""
        if rich_context:
            context = self.builder.build_context(
                result.documents, retrieval=result, include_reliability=True
            )
            warning = self.builder.build_warning(result)
        else:
            context = self.builder.build_context(result.documents)
            warning = None

        last_error: Optional[Exception] = None
        for attempt in range(2):
            try:
                answer = self.generator.generate(question, context, warning=warning)
                if sleep_seconds:
                    time.sleep(sleep_seconds)
                return answer
            except Exception as exc:  # API/rate-limit errors must not kill a 100-question run
                last_error = exc
                time.sleep(max(sleep_seconds, 5.0))

        return f"[generation error: {type(last_error).__name__}: {last_error}]"

    # -- aggregation and output ------------------------------------------
    def _summarise(
        self, rows: List[Dict[str, Any]], systems: Sequence[str], generate: bool
    ) -> List[Dict[str, Any]]:
        names = RETRIEVAL_METRICS + TOPICAL_METRICS + (GENERATION_METRICS if generate else [])
        subsets = [
            ("all", lambda r: True),
            ("version_sensitive", lambda r: r["version_sensitive"] is True),
            ("stable", lambda r: r["version_sensitive"] is False),
        ]

        summary = []
        for system in systems:
            for subset_name, keep in subsets:
                selected = [r for r in rows if r["system"] == system and keep(r)]
                if not selected:
                    continue
                summary.append(
                    {"system": system, "subset": subset_name, "n": len(selected),
                     **M.aggregate(selected, names)}
                )
        return summary

    @staticmethod
    def _fmt(value: Optional[float]) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    def _markdown(self, summary, systems, generate, k) -> str:
        names = RETRIEVAL_METRICS + TOPICAL_METRICS + (GENERATION_METRICS if generate else [])
        compare = "standard" in systems and "reliable" in systems
        out = [f"# ReliableRAG evaluation (top-K = {k})", ""]

        for subset in ("all", "version_sensitive", "stable"):
            block = {s["system"]: s for s in summary if s["subset"] == subset}
            if not block:
                continue

            n = next(iter(block.values()))["n"]
            header = ["Metric"] + list(systems) + (["Delta (reliable - standard)"] if compare else [])
            out += [f"## {subset} (n = {n})", "", "| " + " | ".join(header) + " |",
                    "|" + "---|" * len(header)]

            for name in names:
                cells = [self._fmt(block[s][name]) if s in block else "n/a" for s in systems]
                if compare:
                    a, b = block["standard"][name], block["reliable"][name]
                    cells.append("n/a" if a is None or b is None else f"{b - a:+.3f}")
                out.append("| " + " | ".join([LABELS[name]] + cells) + " |")
            out.append("")

        out += [
            "Strict metrics count a chunk as relevant only if its page matches AND it comes",
            "from the expected version; '(topical)' metrics ignore the version.",
            "Hallucination / citation metrics are citation-level proxies, not a judgement",
            "of every sentence. Outdated rates ignore unversioned collections.",
        ]
        return "\n".join(out) + "\n"

    def _write_outputs(
        self, rows, summary, systems, generate, output_csv, benchmark, k, retriever
    ) -> None:
        out_path = Path(output_csv)
        out_dir = out_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)

        (out_dir / "comparison.md").write_text(
            self._markdown(summary, systems, generate, k), encoding="utf-8"
        )

        config = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "systems": {s: SYSTEMS[s] for s in systems},
            "top_k": k,
            "generate": generate,
            "questions": len(benchmark),
            "benchmark_summary": benchmark.summary(),
            "corpus_versions": retriever.version_catalog,
            "latest_versions": retriever.latest_versions,
            "reliability_weights": vars(retriever.reliability_scorer.weights)
            if hasattr(retriever.reliability_scorer, "weights") else None,
            "use_query_instruction": getattr(retriever, "use_query_instruction", None),
        }
        (out_dir / "run_config.json").write_text(
            json.dumps(config, indent=2, default=str), encoding="utf-8"
        )

        print(f"\nSaved: {out_path}, summary.csv, comparison.md, run_config.json in {out_dir}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Standard RAG vs ReliableRAG")
    parser.add_argument("--benchmark", default="evaluation/benchmark_questions.json")
    parser.add_argument("--output", default="evaluation/results.csv")
    parser.add_argument("--systems", nargs="+", default=["standard", "reliable"], choices=list(SYSTEMS))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--generate", action="store_true", help="also call Gemini for answers")
    parser.add_argument("--sleep", type=float, default=0.0, help="seconds between Gemini calls")
    parser.add_argument("--limit", type=int, help="only the first N questions (quick test)")
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args(argv)

    Evaluator(top_k=args.top_k).run(
        args.benchmark,
        systems=args.systems,
        generate=args.generate,
        output_csv=args.output,
        sleep_seconds=args.sleep,
        limit=args.limit,
        validate=not args.no_validate,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())