# app/agents/manager.py
from app.llm_factory import get_llm
from app.schemas import PreliminaryDecision

PROMPT = """你是投资经理。基于完整辩论记录、四份背景报告和历史决策记忆，给出初步投资决策。
如果存在历史决策记忆，先明确复盘此前判断的对错，再给出本次结论。只允许引用材料中出现的数字，禁止自行计算或编造数字。

历史决策记忆：
{past_decisions}

背景报告：
基本面：{fundamental_report}
风控：{risk_report}
技术面：{technical_report}
情绪：{sentiment_report}

完整辩论记录：
{debate_history}
"""


def _format_history(history) -> str:
    if not history:
        return "（无辩论记录）"
    return "\n".join(f"[第{t.round}轮 {t.role}] {t.content}" for t in history)


def run(state: dict) -> dict:
    llm = get_llm("manager").with_structured_output(PreliminaryDecision)
    prompt = PROMPT.format(
        past_decisions=state.get("past_decisions") or "（该股票暂无历史决策记录）",
        fundamental_report=state["fundamental_report"],
        risk_report=state["risk_report"],
        technical_report=state["technical_report"],
        sentiment_report=state["sentiment_report"],
        debate_history=_format_history(state.get("debate_history", [])),
    )
    decision = llm.invoke(prompt)
    return {"preliminary_decision": decision}
