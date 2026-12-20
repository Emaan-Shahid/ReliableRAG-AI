from __future__ import annotations

from statistics import mean

from agents.base_agent import BaseAgent
from agents.citation_generator import CitationGenerator
from agents.config import HEDGE_BELOW, HIGH_ABOVE, SIM_CEIL, SIM_FLOOR
from agents.state import AgentState

# Tunable weights. Heuristic, explain it as such in the demo.
W_RELIABILITY = 0.6   # avg per-document reliability (your scorer)
W_FRESHNESS = 0.4     # share of versioned docs that are the latest version
CONFLICT_PENALTY = 0.10


def label_for(score: float) -> str:
    return "High" if score >= HIGH_ABOVE else "Medium" if score >= HEDGE_BELOW else "Low"


class VerificationAgent(BaseAgent):
    name = "VerificationAgent"

    def run(self, state: AgentState) -> AgentState:
        docs = state.documents

        if not docs:
            state.reliability_score = 0.0
            state.reliability_label = "None"
            state.verification = {
                "status": "no_evidence",
                "conflict": False,
                "versions": [],
                "latest": None,
                "outdated_sources": [],
                "changes": [],
                "version_warning": None,
                "duplicates_collapsed": state.duplicates_collapsed,
                "relevance": 0.0,
                "best_similarity": 0.0,
            }
            state.log(self.name, "verified", "no evidence retrieved")
            return state

        versioned = [d for d in docs if d.is_versioned]
        freshness = (
            sum(d.is_latest for d in versioned) / len(versioned) if versioned else 1.0
        )
        conflict = bool(state.conflict.get("conflict"))

        # Relevance gates everything: an off-topic but "latest" chunk must not score well.
        best_sim = max(d.similarity for d in docs)
        relevance = min(max((best_sim - SIM_FLOOR) / (SIM_CEIL - SIM_FLOOR), 0.0), 1.0)

        quality = (
            W_RELIABILITY * mean(d.reliability for d in docs)
            + W_FRESHNESS * freshness
            - (CONFLICT_PENALTY if conflict else 0.0)
        )
        score = round(min(max(relevance * quality, 0.0), 1.0), 3)

        outdated = [
            {
                "source": d.source,
                "technology": d.technology,
                "version": d.version,
                "latest": state.latest_versions.get(d.technology),
            }
            for d in versioned
            if not d.is_latest
        ]

        if conflict:
            status = "conflict"
        elif state.changes:
            status = "changed"
        elif outdated:
            status = "outdated"
        else:
            status = "ok"

        state.reliability_score = score
        state.reliability_label = label_for(score)
        state.verification = {
            "status": status,
            "conflict": conflict,
            "versions": state.conflict.get("versions", []),
            "latest": state.conflict.get("latest"),
            "outdated_sources": outdated,
            "changes": state.changes,
            "version_warning": self._warning_text(state, outdated),
            "duplicates_collapsed": state.duplicates_collapsed,
            "relevance": round(relevance, 3),
            "best_similarity": round(best_sim, 3),
        }
        state.log(
            self.name,
            "verified",
            f"score={score} ({state.reliability_label}), relevance={relevance:.2f}, "
            f"conflict={conflict}, outdated_docs={len(outdated)}, "
            f"pages_changed={len(state.changes)}",
        )
        return state

    @staticmethod
    def _warning_text(state: AgentState, outdated: list) -> str | None:
        parts = []

        if state.conflict.get("conflict"):
            parts.append(
                f"Retrieved documents come from different versions "
                f"({', '.join(state.conflict['versions'])}). Prefer the latest "
                f"({state.conflict['latest']}) and explicitly point out any differences."
            )

        for c in state.changes:
            page = CitationGenerator.short_source(c["source"])
            parts.append(
                f"The page {page} changed between {c['compared_with']} and {c['latest']} "
                f"(only {c['unchanged_pct']}% of the older text still appears). "
                f"Answer from the latest version, tell the user older guides for this "
                f"topic may differ, and do not describe specific differences "
                f"unless they appear in the context."
            )

        seen = set()
        for o in outdated:
            key = (o["technology"], o["version"])
            if key not in seen:
                seen.add(key)
                parts.append(
                    f"{o['technology']} {o['version']} is outdated; "
                    f"the latest indexed version is {o['latest']}."
                )
        return " ".join(parts) or None