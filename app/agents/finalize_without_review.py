# app/agents/finalize_without_review.py
"""Terminal node for the `no_debate` ablation variant (design doc §11.3):
"四份背景报告 -> 投资经理直接决策（跳过辩论与风控复核）". This is a pure
data-shape conversion, no LLM call: PreliminaryDecision and FinalDecision share
the same three fields (action/confidence/reasoning), so there is nothing to
downgrade or veto -- the preliminary decision simply becomes the final one.
"""
from app.schemas import FinalDecision


def run(state: dict) -> dict:
    prelim = state["preliminary_decision"]
    if isinstance(prelim, dict):
        action, confidence, reasoning = prelim["action"], prelim["confidence"], prelim["reasoning"]
    else:
        action, confidence, reasoning = prelim.action, prelim.confidence, prelim.reasoning
    return {"final_decision": FinalDecision(action=action, confidence=confidence, reasoning=reasoning)}
