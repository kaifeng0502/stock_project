from app.llm_factory import get_llm
from app.schemas import RiskReview, FinalDecision

PROMPT = """你是风控复核员，站在否决者立场审查投资经理的初步决策。
你只能维持或调低结论，禁止提高 confidence，禁止让"观望"变成有方向性的动作。

初步决策：{preliminary_decision}
风控报告：{risk_report}
情绪报告：{sentiment_report}
"""


def run(state: dict) -> dict:
    prelim = state["preliminary_decision"]
    llm = get_llm("risk_review").with_structured_output(RiskReview)
    review = llm.invoke(PROMPT.format(
        preliminary_decision=prelim,
        risk_report=state["risk_report"],
        sentiment_report=state["sentiment_report"],
    ))

    if review.verdict == "否决":
        final = FinalDecision(action="观望", confidence=min(prelim.confidence, 0.3), reasoning=review.comments)
    elif review.verdict == "下调":
        final = FinalDecision(action=prelim.action, confidence=min(round(prelim.confidence * 0.7, 4), prelim.confidence), reasoning=review.comments)
    else:
        final = FinalDecision(action=prelim.action, confidence=prelim.confidence, reasoning=review.comments)

    if state.get("debate_forced_stop"):
        # §10: debate hit the 6-round hard cutoff without the moderator judging
        # convergence -- annotate the final reasoning accordingly.
        final = final.model_copy(update={"reasoning": final.reasoning + "（辩论未完全收敛，谨慎参考）"})

    return {"risk_review": review, "final_decision": final}
