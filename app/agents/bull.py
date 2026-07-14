from app.llm_factory import get_llm
from app.schemas import DebateTurn

PROMPT = """你是看多分析师（Bull）。基于以下背景材料和辩论历史，提出/强化你的看多论点。
如果看空已经发言，需要针对性反驳其上一轮论点。只允许引用材料中出现的数字，禁止自行计算或编造数字。

基本面报告：{fundamental_report}
风控报告：{risk_report}
技术面报告：{technical_report}
情绪报告：{sentiment_report}

辩论历史：
{debate_history}
"""


def _format_history(history: list[DebateTurn]) -> str:
    if not history:
        return "（尚无辩论历史，这是第一轮）"
    return "\n".join(f"[第{t.round}轮 {t.role}] {t.content}" for t in history)


def run(state: dict) -> dict:
    llm = get_llm("bull")
    history = state.get("debate_history", [])
    prompt = PROMPT.format(
        fundamental_report=state["fundamental_report"],
        risk_report=state["risk_report"],
        technical_report=state["technical_report"],
        sentiment_report=state["sentiment_report"],
        debate_history=_format_history(history),
    )
    content = llm.invoke(prompt).content
    round_no = state.get("debate_round", 0) + 1
    turn = DebateTurn(round=round_no, role="bull", content=content)
    return {"debate_history": history + [turn]}
