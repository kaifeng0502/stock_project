# 子项目①：新闻+多Agent辩论股票分析系统 —— 设计文档

> 状态：设计中（讨论未结束，本文档随讨论持续更新）
> 最近更新：2026-07-14

## 0. 背景与范围

整体思路围绕多Agent辩论 + 知识图谱 + RL因子挖掘三条技术线，决定拆成 3 个独立子项目分阶段实现：

1. **① 新闻抓取 + 多Agent辩论决策**（本文档范围，最核心、可独立跑通）
2. ② 知识图谱语义检索（后续子项目，增强①的上下文）
3. ③ RL因子挖掘（后续子项目，独立量化研究模块）

本文档只覆盖 **子项目①**。

## 1. 关键决策一览

| 决策项 | 选择 |
|---|---|
| 目标市场 | A股（中国大陆） |
| 新闻/财报数据源 | AkShare（先跑通，后续可换Tushare等更优数据源） |
| LLM | 可插拔多家（DeepSeek/Claude/OpenAI），通过 LLMFactory 按配置切换 |
| 技术栈 | Python，前端用 Streamlit |
| Agent编排框架 | LangGraph（StateGraph） |
| 辩论角色 | 基本面分析师、风控分析师、技术面分析师（背景材料提供方） + 看多/看空（辩论方） + 投资经理（决策方） |
| 辩论轮数 | 动态收敛：由LLM/规则判断是否继续，设最大轮数兜底（如6轮）防止死循环 |
| 使用模式 | 单股按需分析 + 历史记录（存SQLite） |

## 2. 整体架构

```
┌─────────────┐     ┌──────────────────────────────────────────┐
│  Streamlit   │────▶│   同进程直接调用（无独立后端服务/无网络跳转） │
│  前端 UI     │◀────│                                            │
└─────────────┘     │   LangGraph StateGraph 编排层              │
                     │                                            │
                     │  ┌──────────┐ ┌──────────┐ ┌──────────┐   │
                     │  │基本面分析师│ │ 风控分析师 │ │技术面分析师│   │  (并行节点)
                     │  └────┬─────┘ └─────┬────┘ └─────┬────┘   │
                     │       └─────────────┼─────────────┘        │
                     │                     ▼                      │
                     │            ┌─────────────────┐             │
                     │            │  看多 ⇄ 看空      │◀─┐          │
                     │            │  动态辩论循环节点  │  │ (LLM判断继续/收敛，最大轮数兜底) │
                     │            └────────┬────────┘  │          │
                     │                     └────────────┘         │
                     │                     ▼                      │
                     │              ┌──────────────┐              │
                     │              │  投资经理节点  │ → 最终决策+信心度 │
                     │              └──────────────┘              │
                     └──────────────────────────┬─────────────────┘
                                                 ▼
                     ┌───────────────────────────────────────┐
                     │  数据层：AkShare(行情/K线/财报/新闻) + SQLite │
                     │  (存分析历史)                            │
                     └───────────────────────────────────────┘
                     ┌───────────────────────────────────────┐
                     │  LLM工厂：可插拔 DeepSeek/Claude/OpenAI  │
                     └───────────────────────────────────────┘
```

## 3. Agent 职责与共享 State

**共享 State（LangGraph StateGraph 的核心数据结构）：**

- `stock_code` / `stock_name`
- `raw_news`：近期新闻列表
- `financial_data`：财报/估值原始数据
- `price_history`：近 N 个月 K线 + 成交量原始数据
- `fundamental_report`：基本面分析师产出
- `risk_report`：风控分析师产出
- `technical_report`：技术面分析师产出（MA/RSI/MACD/成交量趋势等指标解读）
- `debate_history`：看多/看空历次发言列表（角色+内容+轮次）
- `debate_round`：当前轮次计数（最大轮数兜底，如6轮）
- `should_continue_debate`：收敛判断节点写入的布尔值
- `final_decision`：`{action: 买入/卖出/观望, confidence: 0-1, reasoning: 摘要}`

**节点职责：**

1. **基本面分析师 Agent**：输入 `financial_data`，输出估值水平/盈利趋势/行业地位分析（`fundamental_report`）。不参与辩论，只提供背景材料。
2. **风控分析师 Agent**：输入 `financial_data` + `raw_news`，输出主要风险点（商誉减值/诉讼/行业政策风险等）（`risk_report`）。只提供背景材料。
3. **技术面分析师 Agent**：输入 `price_history`，计算并解读 MA/RSI/MACD/成交量趋势等常见技术指标，输出 `technical_report`。只提供背景材料。
4. **看多 Agent（Bull）**：输入新闻 + 三份背景报告 + 已有辩论历史，输出本轮看多论点；非首轮需针对性反驳看空上一轮论点。
5. **看空 Agent（Bear）**：结构对称，反驳看多观点。
6. **收敛判断（Moderator）**：判断双方是否开始重复论点/无新增信息 → 决定 `should_continue_debate`，或轮次达上限强制结束。
7. **投资经理 Agent**：输入完整 `debate_history` + 三份背景报告，输出结构化最终决策 `final_decision`。

三个背景分析师（基本面/风控/技术面）地位平等、并行执行，均不参与辩论本身，只作为看多/看空的输入材料。

## 4. 数据流

1. 用户在 Streamlit 输入股票代码（如 `600519`）点击"开始分析"
2. 后端调用 AkShare 拉取：① 近期个股新闻/公告，② 最新财报关键指标（PE/PB/ROE/营收增速等），③ 近 N 个月K线+成交量
3. 若新闻数据不足（冷门股/接口波动），降级用行业/大盘新闻兜底，并在结果中标注"新闻数据不足"
4. 触发 LangGraph 图执行，Streamlit 实时展示每个节点产出（先出三份背景报告，再逐轮出看多看空发言，最后出投资经理结论）
5. 分析完成后，整条 State（含完整辩论记录）序列化存入 SQLite
6. 历史记录页可按股票代码/时间筛选回看

**SQLite 表设计（简化）：**

- `analysis_runs`：`id, stock_code, stock_name, created_at, final_action, confidence, status(success/failed)`
- `analysis_details`：`run_id, fundamental_report, risk_report, technical_report, debate_history(json), reasoning`

**LLM 工厂：** `LLMFactory` 根据配置（`.env` 中 `LLM_PROVIDER=deepseek/claude/openai`）返回对应 LangChain ChatModel 实例，各 Agent 节点统一从工厂取模型，不写死 provider。

## 5. 错误处理原则

- AkShare 接口超时/无数据 → 该次分析标记 `status=failed`，返回明确错误信息，不让 LangGraph 带着残缺数据继续跑
- LLM 调用失败（超时/限流）→ 节点级别重试 1 次，仍失败则整体分析失败，不做静默降级
- 辩论轮次达最大值（6轮）仍未收敛 → 强制进入投资经理节点，最终结论中注明"辩论未完全收敛，谨慎参考"

## 6. 项目目录结构

```
stock_project/
├── app/
│   ├── agents/          # 各Agent节点实现（bull.py, bear.py, fundamental.py, risk.py, technical.py, moderator.py, manager.py）
│   ├── graph.py         # LangGraph StateGraph 组装
│   ├── state.py         # 共享State的TypedDict定义
│   ├── data/
│   │   ├── akshare_client.py   # 封装AkShare调用（新闻/财报/K线）
│   │   └── indicators.py       # MA/RSI/MACD等技术指标计算
│   ├── llm_factory.py   # 可插拔LLM工厂
│   ├── db.py            # SQLite读写（analysis_runs/analysis_details）
│   └── config.py        # 环境变量/配置加载
├── ui/
│   └── streamlit_app.py # Streamlit前端入口
├── tests/
│   ├── test_agents/     # 各Agent单元测试（mock LLM）
│   ├── test_data/       # 数据层测试（mock AkShare返回）
│   └── test_graph.py    # 端到端图执行测试（mock LLM+数据）
├── docs/superpowers/specs/   # 设计文档（已有）
├── .env.example
├── requirements.txt
└── README.md
```

## 7. 测试计划

- **Agent单元测试**：每个Agent节点函数接收固定的mock State，mock掉LLM调用（用一个假的ChatModel返回预设文本），断言输出字段格式正确（如 `final_decision` 包含合法的 `action` 枚举值）
- **数据层测试**：mock AkShare返回的DataFrame，测试 `indicators.py` 里技术指标计算的正确性（用已知输入验证MA/RSI计算结果），测试数据缺失时的降级逻辑
- **图执行测试**：用mock LLM（固定按预设脚本回复，模拟"看多看空吵2轮后收敛"）跑一次完整图，断言辩论轮数、最终写入SQLite的记录符合预期
- **不做**：真实LLM/真实AkShare的集成测试放在CI之外，作为手动烟雾测试（因为有网络依赖和token成本）
