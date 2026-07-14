from app.llm_factory import get_llm
from app.schemas import FinalDecision

PROMPT = """你是股票分析师。基于以下全部原始数据，直接给出投资决策（买入/卖出/观望）。
只允许引用材料中出现的数字，禁止自行计算或编造数字。

财报数据：{financial_data}
技术指标：{indicators}
新闻：{raw_news}
"""


def run(state: dict) -> dict:
    llm = get_llm("single_llm").with_structured_output(FinalDecision)
    decision = llm.invoke(PROMPT.format(
        financial_data=state["financial_data"],
        indicators=state["indicators"],
        raw_news=state["raw_news"],
    ))
    return {"final_decision": decision}
