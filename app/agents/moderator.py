from pydantic import BaseModel
from app.llm_factory import get_llm

MAX_ROUNDS = 6


class ConvergenceCheck(BaseModel):
    should_continue: bool
    reason: str


PROMPT = """你是辩论收敛判断员。基于以下完整辩论历史，判断看多和看空是否已经开始重复论点、没有新增信息量。
如果双方仍在提出新论据，应继续辩论；如果已经原地打转，应停止。

辩论历史：
{debate_history}
"""


def run(state: dict) -> dict:
    current_round = state.get("debate_round", 0) + 1
    if current_round >= MAX_ROUNDS:
        # §10: "辩论轮次达 6 轮仍未收敛 -> 强制进入投资经理节点，最终结论中注明
        # '辩论未完全收敛，谨慎参考'". debate_forced_stop distinguishes this
        # hard-cutoff stop from a genuine LLM-judged convergence, so a
        # downstream node (manager/risk_review) can append the annotation.
        return {"debate_round": current_round, "should_continue_debate": False, "debate_forced_stop": True}

    history = state["debate_history"]
    history_text = "\n".join(f"[第{t.round}轮 {t.role}] {t.content}" for t in history)
    llm = get_llm("moderator").with_structured_output(ConvergenceCheck)
    check = llm.invoke(PROMPT.format(debate_history=history_text))
    return {"debate_round": current_round, "should_continue_debate": check.should_continue}
