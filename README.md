# 多Agent股票辩论分析系统

> 本项目为学习与研究用途的多智能体架构实验平台，所有输出仅为模型生成的分析文本，
> **不构成投资建议，不提供实盘交易指令**。

## 功能

- 拉取 A 股个股新闻、财报、K 线（AkShare）
- 四个背景分析师（基本面/风控/技术面/情绪）并行产出报告
- 看多/看空动态辩论（LangGraph StateGraph，最大 6 轮，自动收敛判断）
- 投资经理初步决策 + 风控复核（只能降级/否决）
- SQLite 记录历史决策，T+N 前向回填计算 alpha / 命中率 / 置信度校准
- 三 variant 消融对比（single_llm / no_debate / full）量化架构价值
- Streamlit 三页 UI：分析 / 历史记录 / 评估看板

设计文档：`docs/superpowers/specs/2026-07-14-multi-agent-trader-design.md`

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env   # 填入至少一个 provider 的 API key
pytest                  # 运行全部单元测试
streamlit run ui/streamlit_app.py
```

## 目录结构

见 `docs/superpowers/specs/2026-07-14-multi-agent-trader-design.md` §12。

## 免责声明

本项目所有分析结论均由大语言模型生成，仅供技术学习与研究参考，
不构成任何投资建议，使用者需自行承担基于本工具做出的任何决策的风险。
