from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional


class Stage(str, Enum):
    START = "start"
    RETRIEVE = "retrieve"
    VERIFY = "verify"
    RESPOND = "respond"
    DONE = "done"
    FAILED = "failed"


@dataclass
class RetrievedDoc:
    """Normalized view of one chunk returned by VersionAwareRetriever."""
    content: str
    source: str = "unknown"
    technology: Optional[str] = None
    version: Optional[str] = None
    similarity: float = 0.0          # cosine, 0..1
    reliability: float = 0.0         # reliability_score_v2 from your scorer
    is_versioned: bool = False
    is_latest: bool = True
    also_in_versions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceEvent:
    agent: str
    action: str
    detail: str = ""
    duration_ms: float = 0.0


@dataclass
class AgentState:
    # inputs
    query: str
    top_k: int = 5

    # written by RetrievalAgent
    documents: List[RetrievedDoc] = field(default_factory=list)
    conflict: Dict[str, Any] = field(default_factory=dict)
    warnings: List[Dict[str, Any]] = field(default_factory=list)
    latest_versions: Dict[str, str] = field(default_factory=dict)
    duplicates_collapsed: int = 0
    changes: List[Dict[str, Any]] = field(default_factory=list)   # pages that changed vs older versions

    # written by VerificationAgent
    verification: Dict[str, Any] = field(default_factory=dict)
    reliability_score: Optional[float] = None
    reliability_label: str = "n/a"

    # written by Supervisor (decision) and ResponseAgent
    mode: str = "answer"             # "answer" | "hedge" | "refuse"
    answer: Optional[str] = None
    citations: List[str] = field(default_factory=list)

    # control
    stage: Stage = Stage.START
    retries: int = 0
    error: Optional[str] = None
    trace: List[TraceEvent] = field(default_factory=list)

    def log(self, agent: str, action: str, detail: str = "", duration_ms: float = 0.0) -> None:
        self.trace.append(TraceEvent(agent, action, detail, round(duration_ms, 1)))

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["stage"] = self.stage.value
        return data