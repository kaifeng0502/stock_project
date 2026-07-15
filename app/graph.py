import sqlite3

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from app.state import TraderState
from app.agents import (
    fundamental, risk, technical, sentiment,
    bull, bear, moderator, manager, risk_review, single_llm, finalize_without_review,
)

ANALYSTS = ("fundamental", "risk", "technical", "sentiment")
ANALYST_MODULES = {
    "fundamental": fundamental, "risk": risk, "technical": technical, "sentiment": sentiment,
}


def _should_continue(state: TraderState) -> str:
    return "bull" if state.get("should_continue_debate") else "manager"


def build_graph(variant: str = "full") -> StateGraph:
    graph = StateGraph(TraderState)

    if variant == "single_llm":
        graph.add_node("single_llm", single_llm.run)
        graph.add_edge(START, "single_llm")
        graph.add_edge("single_llm", END)
        return graph

    for name in ANALYSTS:
        graph.add_node(name, ANALYST_MODULES[name].run)
        graph.add_edge(START, name)

    graph.add_node("manager", manager.run)

    if variant == "no_debate":
        # §11.3: "四份背景报告 -> 投资经理直接决策（跳过辩论与风控复核）" --
        # skip BOTH the debate AND the risk review, straight to a pass-through
        # final decision. risk_review must never be reachable in this variant.
        graph.add_node("finalize_without_review", finalize_without_review.run)
        for name in ANALYSTS:
            graph.add_edge(name, "manager")
        graph.add_edge("manager", "finalize_without_review")
        graph.add_edge("finalize_without_review", END)
        return graph

    graph.add_node("risk_review", risk_review.run)
    graph.add_edge("manager", "risk_review")
    graph.add_edge("risk_review", END)

    # variant == "full"
    graph.add_node("bull", bull.run)
    graph.add_node("bear", bear.run)
    graph.add_node("moderator", moderator.run)

    for name in ANALYSTS:
        graph.add_edge(name, "bull")

    graph.add_edge("bull", "bear")
    graph.add_edge("bear", "moderator")
    graph.add_conditional_edges("moderator", _should_continue, {"bull": "bull", "manager": "manager"})
    return graph


def compile_graph(variant: str = "full", checkpoint_path: str = "checkpoints.db"):
    graph = build_graph(variant)
    # NOTE: SqliteSaver.from_conn_string(...) in the installed langgraph-checkpoint-sqlite
    # (3.0.3, langgraph 1.1.8) is a @contextmanager generator, not a plain factory: calling
    # it returns a _GeneratorContextManager, and passing that to graph.compile(checkpointer=...)
    # raises TypeError("Invalid checkpointer provided ... Received _GeneratorContextManager").
    # We need a SqliteSaver instance that stays alive for the lifetime of the returned
    # compiled graph (compile_graph returns before any `with` block would exit), so we
    # open the sqlite3 connection directly and construct SqliteSaver(conn) ourselves,
    # mirroring what from_conn_string does internally minus the auto-close on context exit.
    conn = sqlite3.connect(checkpoint_path, check_same_thread=False)
    saver = SqliteSaver(conn)
    compiled = graph.compile(checkpointer=saver)
    # Expose the raw connection so callers (app/pipeline.py) can close it after
    # a run completes -- compile_graph is called once per run_analysis (up to
    # hundreds of times across a batch/ablation sweep) and this connection would
    # otherwise leak file descriptors for the lifetime of the process.
    compiled._checkpoint_conn = conn
    return compiled
