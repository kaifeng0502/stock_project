from app.llm_factory import get_llm
from app.schemas import TechnicalReport

PROMPT = """你是技术面分析师。以下指标已由确定性代码计算完成，你只需要解读，不允许自行计算或修改任何数值。

技术指标：
{indicators}
"""


def run(state: dict) -> dict:
    llm = get_llm("technical").with_structured_output(TechnicalReport)
    report = llm.invoke(PROMPT.format(indicators=state["indicators"]))
    return {"technical_report": report}
