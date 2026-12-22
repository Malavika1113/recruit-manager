"""LangGraph wiring.

START
  |
parse_job ──(fan-out: Send per resume)──> ingest_resume ─┐
                                                          v
                                                   plan_assessment
  ┌──(fan-out: Send per candidate)──> assess_candidate ──┘
  v
rank ─> compare ──(fan-out: Send per shortlisted candidate + role kit)──> interview_kit
                                                                             |
                                                                          finalize ─> END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from talent_agent.graph.nodes import Nodes, WorkflowConfig, unique_candidates
from talent_agent.graph.state import WorkflowState
from talent_agent.llm.analyst import Analyst
from talent_agent.matching import ScoringPolicy, interview_shortlist
from talent_agent.storage.base import Store

__all__ = ["WorkflowConfig", "build_workflow"]


def build_workflow(
    analyst: Analyst,
    store: Store,
    config: WorkflowConfig | None = None,
    policy: ScoringPolicy | None = None,
):
    config = config or WorkflowConfig()
    nodes = Nodes(analyst, store, config, policy)

    def route_resumes(state: WorkflowState):
        resumes = state.get("resumes", [])
        if not resumes:
            return "plan_assessment"
        return [Send("ingest_resume", {"resume": r}) for r in resumes]

    def route_candidates(state: WorkflowState):
        candidates = unique_candidates(state.get("candidates", []))
        if not candidates:
            return "rank"
        return [Send("assess_candidate", {"job": state["job"], "candidate": c}) for c in candidates]

    def route_interviews(state: WorkflowState):
        """Only write questions that are missing: kits from an earlier run are kept as they are."""
        ranking = state["comparison"].ranking
        have = {k.candidate_id for k in state.get("reused_kits", [])}
        tasks = []
        if None not in have:
            tasks.append(Send("interview_kit", {"job": state["job"], "assessment": None}))
        tasks += [
            Send("interview_kit", {"job": state["job"], "assessment": a})
            for a in interview_shortlist(ranking, config.interview_top_n)
            if a.candidate_id not in have
        ]
        return tasks or "finalize"

    graph = StateGraph(WorkflowState)
    graph.add_node("parse_job", nodes.parse_job)
    graph.add_node("ingest_resume", nodes.ingest_resume)
    graph.add_node("plan_assessment", lambda state: {})  # join point after the ingest fan-out
    graph.add_node("assess_candidate", nodes.assess_candidate)
    graph.add_node("rank", nodes.rank)
    graph.add_node("compare", nodes.compare)
    graph.add_node("interview_kit", nodes.interview_kit)
    graph.add_node("finalize", nodes.finalize)

    graph.add_edge(START, "parse_job")
    graph.add_conditional_edges("parse_job", route_resumes, ["ingest_resume", "plan_assessment"])
    graph.add_edge("ingest_resume", "plan_assessment")
    graph.add_conditional_edges("plan_assessment", route_candidates, ["assess_candidate", "rank"])
    graph.add_edge("assess_candidate", "rank")
    graph.add_edge("rank", "compare")
    graph.add_conditional_edges("compare", route_interviews, ["interview_kit", "finalize"])
    graph.add_edge("interview_kit", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()
