from app.llm_factory import get_llm
from app.schemas import RiskReport

PROMPT = """你是风控分析师。基于以下财报数据和新闻，输出主要风险点（如商誉减值、诉讼、行业政策风险等）。
只允许引用材料中出现的数字，禁止自行计算或编造数字。

财报数据：
{financial_data}

新闻：
{raw_news}
"""


def run(state: dict) -> dict:
    llm = get_llm("risk").with_structured_output(RiskReport)
    report = llm.invoke(PROMPT.format(
        financial_data=state["financial_data"],
        raw_news=state["raw_news"],
    ))
    return {"risk_report": report}
