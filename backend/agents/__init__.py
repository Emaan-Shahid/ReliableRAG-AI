"""Agentic layer for ReliableRAG AI 2.0.""""""Agentic layer for ReliableRAG AI 2.0."""
from agents.citation_generator import CitationGenerator
from agents.response_agent import ResponseAgent
from agents.retrieval_agent import RetrievalAgent
from agents.supervisor_agent import SupervisorAgent
from agents.verification_agent import VerificationAgent


def build_supervisor(retriever, generator) -> SupervisorAgent:
    return SupervisorAgent(
        retrieval=RetrievalAgent(retriever),
        verification=VerificationAgent(),
        response=ResponseAgent(generator, CitationGenerator()),
    )