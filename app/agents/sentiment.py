from app.llm_factory import get_llm
from app.schemas import SentimentReport

PROMPT = """你是新闻/情绪分析师。基于以下新闻，做事件归类（业绩/监管/行业/传闻）与情绪打分（利多/利空/中性 + 强度）。
如果新闻数量过少或质量不足，请将 data_sufficient 设为 false。只允许引用材料中出现的数字，禁止自行计算或编造数字。

新闻：
{raw_news}
"""


def run(state: dict) -> dict:
    llm = get_llm("sentiment").with_structured_output(SentimentReport)
    report = llm.invoke(PROMPT.format(raw_news=state["raw_news"]))
    return {"sentiment_report": report}
