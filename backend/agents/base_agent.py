from __future__ import annotations

import time
from abc import ABC, abstractmethod

from agents.state import AgentState   # was: from backend.agents.state import AgentState


class BaseAgent(ABC):
    """
    Every agent implements `run(state) -> state`.
    Calling the agent (`agent(state)`) adds timing, trace logging
    and error capture, so the Supervisor never crashes on one bad step.
    """

    name: str = "BaseAgent"

    @abstractmethod
    def run(self, state: AgentState) -> AgentState:
        ...

    def __call__(self, state: AgentState) -> AgentState:
        start = time.perf_counter()
        try:
            state = self.run(state)
            state.log(self.name, "completed", duration_ms=(time.perf_counter() - start) * 1000)
        except Exception as exc:  # noqa: BLE001 - we want to capture everything for the trace
            state.error = f"{self.name} failed: {exc}"
            state.log(self.name, "error", str(exc), (time.perf_counter() - start) * 1000)
        return state