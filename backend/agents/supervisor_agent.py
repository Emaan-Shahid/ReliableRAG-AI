from __future__ import annotations

from agents.base_agent import BaseAgent
from agents.config import HEDGE_BELOW, MAX_RETRIES, MAX_STEPS, REFUSE_BELOW, RETRY_BELOW
from agents.state import AgentState, Stage

# Retry only if the topic matches but evidence is weak.
# Below this relevance the question is off-topic, so a wider search cannot help.
MIN_RELEVANCE_TO_RETRY = 0.4


class SupervisorAgent:
    name = "SupervisorAgent"

    def __init__(self, retrieval: BaseAgent, verification: BaseAgent, response: BaseAgent) -> None:
        self.agents = {
            Stage.RETRIEVE: retrieval,
            Stage.VERIFY: verification,
            Stage.RESPOND: response,
        }

    def run(self, query: str, top_k: int = 5) -> AgentState:
        state = AgentState(query=query, top_k=top_k)
        state.log(self.name, "received_query", query)
        state.stage = Stage.RETRIEVE

        for _ in range(MAX_STEPS):
            if state.stage in (Stage.DONE, Stage.FAILED):
                break
            ran = state.stage
            state = self.agents[ran](state)
            state.stage = self._next_stage(state, ran)
        else:
            state.error = "Supervisor step limit reached"
            state.stage = Stage.FAILED

        state.log(self.name, "finished", f"stage={state.stage.value}")
        return state

    # ---------------------------------------------------------------- routing
    def _next_stage(self, state: AgentState, ran: Stage) -> Stage:
        if state.error:
            state.log(self.name, "route", f"error -> {Stage.FAILED.value}")
            return Stage.FAILED

        if ran == Stage.RETRIEVE:
            if not state.documents and state.retries < MAX_RETRIES:
                state.retries += 1
                state.log(self.name, "route", "no documents -> retry retrieval (wider top_k)")
                return Stage.RETRIEVE
            state.log(self.name, "route", "-> verify")
            return Stage.VERIFY

        if ran == Stage.VERIFY:
            score = state.reliability_score or 0.0
            relevance = state.verification.get("relevance", 0.0)

            if (
                state.documents
                and score < RETRY_BELOW
                and relevance > MIN_RELEVANCE_TO_RETRY
                and state.retries < MAX_RETRIES
            ):
                state.retries += 1
                state.log(
                    self.name, "route",
                    f"score {score} low but on-topic (relevance {relevance}) -> retry retrieval (wider top_k)",
                )
                return Stage.RETRIEVE

            if not state.documents or score < REFUSE_BELOW:
                state.mode = "refuse"
            elif score < HEDGE_BELOW:
                state.mode = "hedge"
            else:
                state.mode = "answer"
            state.log(self.name, "route", f"score {score} -> respond (mode={state.mode})")
            return Stage.RESPOND

        state.log(self.name, "route", "-> done")
        return Stage.DONE