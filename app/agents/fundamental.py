from app.llm_factory import get_llm
from app.schemas import FundamentalReport

PROMPT = """你是基本面分析师。基于以下财报数据，输出估值水平、盈利趋势、行业地位的分析。
只允许引用材料中出现的数字，禁止自行计算或编造数字。

财报数据：
{financial_data}
"""


def run(state: dict) -> dict:
    llm = get_llm("fundamental").with_structured_output(FundamentalReport)
    report = llm.invoke(PROMPT.format(financial_data=state["financial_data"]))
    return {"fundamental_report": report}
