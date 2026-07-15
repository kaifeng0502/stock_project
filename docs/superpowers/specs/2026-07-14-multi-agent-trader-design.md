# 子项目①：新闻+多Agent辩论股票分析系统 —— 设计文档

> 状态：设计定稿，可进入开发
> 最近更新：2026-07-14
> 定位声明：本系统仅用于学习与研究，输出不构成任何投资建议，不提供实盘交易指令。

## 0. 背景与范围

整体思路围绕多Agent辩论 + 知识图谱 + RL因子挖掘三条技术线，拆成 3 个独立子项目分阶段实现：

1. **① 新闻抓取 + 多Agent辩论决策**（本文档范围，最核心、可独立跑通）
2. ② 知识图谱语义检索（后续子项目，增强①的上下文）
3. ③ RL因子挖掘（后续子项目，独立量化研究模块）

本文档只覆盖 **子项目①**。

## 1. 设计原则

以下原则约束所有模块的实现，出现冲突时以本节为准。

### 1.1 数字归代码，叙述归 LLM

严格分离确定性金融计算与 LLM 叙述：

- **所有金融数字由纯 Python 计算产生**：技术指标（MA/RSI/MACD）、估值比率（PE/PB/ROE）、收益率、超额收益、命中率、校准指标，全部走 `indicators.py` / `eval/metrics.py` 的确定性代码路径。LLM 的任何输出中不允许出现自行计算或凭空生成的数字。
- **LLM 只负责推理、综合、解释、报告撰写**：分析师报告、辩论发言、决策理由均基于注入 prompt 的既有数字进行解读。prompt 中须明确指示"只允许引用材料中出现的数字，禁止自行计算"。
- **数字溯源（provenance）**：报告中引用的关键数字必须能对应回 State 中的原始字段。评估层实现自动校验：抽取报告中的数字，比对 `financial_data` / `price_history` / `indicators` 中是否存在，不存在计为幻觉数字，纳入报告质量指标（见 §11.4）。

### 1.2 前向评估优先，禁止"假装回测"

LLM 预训练语料包含历史行情与新闻，让模型"假装站在过去某天分析"存在系统性前视偏差（lookahead bias），回测收益虚高。因此：

- 评估以**真实当下触发的决策 + T+N 事后回填**为准（前向评估，天然无污染）。
- 不实现基于历史日期的收益回测功能。

### 1.3 失败显式化

数据缺失、LLM 调用失败均显式标记失败，不静默降级、不带残缺数据继续跑。

### 1.4 架构价值必须被消融实验证明

多智能体辩论相对单 LLM 直答的增益，通过消融对比（§11.3）量化验证，评估基础设施与主流程同等优先级开发。

## 2. 关键决策一览

| 决策项 | 选择 |
|---|---|
| 目标市场 | A股（中国大陆） |
| 新闻/财报数据源 | AkShare（先跑通，数据层做好封装便于后续换 Tushare 等） |
| LLM | 可插拔多家（DeepSeek/Claude/OpenAI），LLMFactory 按配置切换，支持按节点分级 |
| 技术栈 | Python，前端 Streamlit |
| Agent编排框架 | LangGraph（StateGraph）+ SqliteSaver Checkpointer |
| 背景分析师 | 基本面、风控、技术面、新闻/情绪（四者并行，只提供材料，不参与辩论） |
| 辩论方 | 看多（Bull）/ 看空（Bear） |
| 决策链 | 投资经理（初步决策）→ 风控复核（只可降级）→ 最终决策 |
| 辩论轮数 | 动态收敛（Moderator 判断）+ 最大 6 轮兜底 |
| 记忆机制 | 同股历史决策 + 已实现 alpha 注入投资经理 prompt |
| 输出格式 | 各节点 Pydantic 结构化输出 |
| 评估闭环 | T+N 回填 / alpha / 命中率 / 置信度校准 / 消融对比 / 批量评估模式 |
| 使用模式 | 单股按需分析 + 历史记录 + 评估看板（存 SQLite） |

## 3. 整体架构

```
┌─────────────┐   ┌────────────────────────────────────────────────────┐
│  Streamlit   │──▶│  同进程直接调用（无独立后端服务/无网络跳转）           │
│  前端 UI     │◀──│                                                      │
│  ├ 分析页    │   │  LangGraph StateGraph（SqliteSaver checkpoint）      │
│  ├ 历史页    │   │                                                      │
│  └ 评估看板  │   │  ┌────────┐ ┌────────┐ ┌────────┐ ┌──────────┐      │
└─────────────┘   │  │基本面   │ │风控     │ │技术面   │ │新闻/情绪  │  (四并行节点)
                   │  └───┬────┘ └───┬────┘ └───┬────┘ └────┬─────┘      │
                   │      └──────────┴─────┬────┴───────────┘            │
                   │                       ▼                             │
                   │            ┌─────────────────┐                      │
                   │            │  看多 ⇄ 看空     │◀─┐                   │
                   │            │  动态辩论循环    │  │(收敛判断/最大6轮)  │
                   │            └────────┬────────┘──┘                   │
                   │                     ▼                               │
                   │      ┌──────────────────────────┐                   │
                   │      │ 投资经理（初步决策）        │◀── 记忆注入        │
                   │      └────────────┬─────────────┘   (历史决策+alpha) │
                   │                   ▼                                 │
                   │      ┌──────────────────────────┐                   │
                   │      │ 风控复核（可降级/否决）     │→ 最终决策+信心度   │
                   │      └──────────────────────────┘                   │
                   └───────────────────────┬─────────────────────────────┘
                                           ▼
                   ┌────────────────────────────────────────────────┐
                   │ 数据层：AkShare(行情/K线/财报/新闻) + SQLite       │
                   │ (分析历史 + decision_outcomes 回填表)             │
                   └────────────────────────────────────────────────┘
                   ┌────────────────────────────────────────────────┐
                   │ LLMFactory：多provider + 按节点分级(fast/deep)    │
                   └────────────────────────────────────────────────┘
                   ┌────────────────────────────────────────────────┐
                   │ 评估层：T+N回填任务 + 指标计算 + 消融跑批          │
                   └────────────────────────────────────────────────┘
```

## 4. Agent 职责与共享 State

### 4.1 共享 State

LangGraph StateGraph 的核心数据结构（TypedDict，字段值用 Pydantic 模型）：

- `stock_code` / `stock_name`
- `raw_news`：近期新闻列表
- `financial_data`：财报/估值原始数据（PE/PB/ROE/营收增速等）
- `price_history`：近 N 个月 K线 + 成交量原始数据
- `indicators`：由 `indicators.py` 确定性计算的技术指标数值（MA/RSI/MACD/成交量趋势等，LLM 只读）
- `fundamental_report`：基本面分析师产出
- `risk_report`：风控分析师产出
- `technical_report`：技术面分析师产出
- `sentiment_report`：新闻/情绪分析师产出
- `past_decisions`：记忆注入内容——该股历史决策及已实现 alpha（来自 SQLite，可为空）
- `debate_history`：看多/看空历次发言列表（角色+内容+轮次）
- `debate_round`：当前轮次计数
- `should_continue_debate`：收敛判断节点写入的布尔值
- `preliminary_decision`：投资经理初步决策
- `risk_review`：风控复核意见 `{verdict: 通过/下调/否决, comments}`
- `final_decision`：`{action: 买入/卖出/观望, confidence: 0-1, reasoning}`

### 4.2 节点职责

模型分级标注：fast=快/廉价模型，deep=强模型（见 §8）。

1. **基本面分析师（fast）**：输入 `financial_data`，输出估值水平/盈利趋势/行业地位分析（`fundamental_report`）。
2. **风控分析师（fast）**：输入 `financial_data` + `raw_news`，输出主要风险点：商誉减值/诉讼/行业政策风险等（`risk_report`）。
3. **技术面分析师（fast）**：输入 `indicators`（已算好的数值），只做解读不做计算，输出 `technical_report`。
4. **新闻/情绪分析师（fast）**：输入 `raw_news`，做事件归类（业绩/监管/行业/传闻）与情绪打分（利多/利空/中性 + 强度），输出结构化 `sentiment_report`。辩论方不接触原始新闻，只读此报告，降低被噪声新闻带偏的概率。为后续接入股吧/雪球舆情预留接口。
5. **看多 Agent / Bull（deep）**：输入四份背景报告 + 已有辩论历史，输出本轮看多论点；非首轮需针对性反驳看空上一轮论点。
6. **看空 Agent / Bear（deep）**：结构对称，反驳看多观点。
7. **收敛判断 Moderator（fast）**：判断双方是否开始重复论点/无新增信息，写 `should_continue_debate`；轮次达 6 轮强制结束。
8. **投资经理（deep）**：输入完整 `debate_history` + 四份背景报告 + `past_decisions` 记忆，输出 `preliminary_decision`。prompt 要求先显式复盘历史决策的对错，再给出本次结论。
9. **风控复核（deep）**：输入 `preliminary_decision` + `risk_report` + `sentiment_report`，站在"否决者"立场审查：论据是否覆盖主要风险、confidence 是否过高。**只允许降级**：可下调 confidence、可将"买入/卖出"改为"观望"，不可反向升级、不可提高 confidence。输出 `risk_review` 与 `final_decision`。

四个背景分析师地位平等、并行执行，均不参与辩论本身。

## 5. 记忆/反思注入

复用 SQLite 历史数据，实现"从自己过去的判断中学习"：

1. 分析开始时，查询 `analysis_runs` JOIN `decision_outcomes`，取该股票最近 5 条已回填记录。
2. 拼接为记忆块，格式：`[2026-05-10] 决策=买入 conf=0.8 → T+20 alpha=-4.2%（错误）。当时理由摘要：...`。
3. 注入投资经理 prompt，要求先回答"此前判断错在哪/对在哪、本次是否吸取教训"再输出决策。
4. 无历史记录时跳过，prompt 中不出现记忆段落。

历史收益率与 alpha 全部由回填任务用代码计算（§1.1），LLM 只读不算。

## 6. 数据流

1. 用户在 Streamlit 输入股票代码（如 `600519`）点击"开始分析"。
2. 调用 AkShare 拉取：① 近期个股新闻/公告，② 最新财报关键指标，③ 近 N 个月K线+成交量；`indicators.py` 先行计算全部技术指标写入 `indicators`。
3. 新闻数据不足（冷门股/接口波动）→ 降级用行业/大盘新闻兜底，并在 `sentiment_report` 中标注"新闻数据不足"。
4. 查询该股历史决策构造 `past_decisions`。
5. 触发 LangGraph 图执行（带 checkpoint），Streamlit 按节点实时展示：四份背景报告 → 逐轮辩论发言 → 初步决策 → 风控复核 → 最终结论。
6. 整条 State 序列化存入 SQLite；同时向 `decision_outcomes` 插入一条待回填记录。
7. 每日定时任务（或应用启动时惰性触发）对到期记录回填 T+5 / T+20 收益、基准收益、行业指数收益，计算 alpha 与命中。

## 7. 数据库设计（SQLite）

```
analysis_runs
  id, stock_code, stock_name, created_at,
  final_action, confidence,
  run_mode,          -- user / batch / ablation
  variant,           -- full / no_debate / single_llm
  status             -- success / failed

analysis_details
  run_id,
  fundamental_report, risk_report, technical_report, sentiment_report,
  debate_history(json), preliminary_decision(json), risk_review(json),
  reasoning, token_cost, latency_ms, debate_rounds

decision_outcomes
  run_id, action, confidence, decided_at,
  t5_return, t20_return,
  benchmark_t5, benchmark_t20,      -- 沪深300
  industry_t5, industry_t20,        -- 行业指数
  alpha_t5, alpha_t20,
  hit_t5, hit_t20,
  backfilled_at                     -- NULL 表示待回填
```

## 8. LLM 工厂与按节点模型配置

`LLMFactory.get(node_name)` 返回该节点应使用的 LangChain ChatModel 实例。解析优先级（找到即用，不继续往下找）：

1. **节点级覆盖**：`.env` 中若存在 `LLM_NODE_<NODE>_PROVIDER` / `LLM_NODE_<NODE>_MODEL`，直接使用（如需给 Bull/Bear 单独换一个更强的模型，只改这两行）。
2. **分级默认值**：否则按该节点在 §4.2 声明的 tier（fast/deep）取 `LLM_TIER_<TIER>_PROVIDER` / `LLM_TIER_<TIER>_MODEL`。
3. 两级都未配置 → 启动时报错，不静默回退到某个硬编码默认值（遵循 §1.3 失败显式化原则）。

配置示例（`.env`）：

```
# 分级默认值（多数节点用这个，不用逐个配置）
LLM_TIER_FAST_PROVIDER=deepseek     LLM_TIER_FAST_MODEL=deepseek-chat
LLM_TIER_DEEP_PROVIDER=deepseek     LLM_TIER_DEEP_MODEL=deepseek-reasoner

# 节点级覆盖（可选，优先级高于分级默认值）
LLM_NODE_BULL_PROVIDER=anthropic    LLM_NODE_BULL_MODEL=claude-sonnet-5
LLM_NODE_BEAR_PROVIDER=anthropic    LLM_NODE_BEAR_MODEL=claude-sonnet-5
```

- 各 Agent 节点在 §4.2 声明所需 tier 作为默认档位，不写死 provider/model；需要单独调优某个节点时再加节点级覆盖，不必逐一配置全部 9 个节点。
- 背景分析/收敛判断类任务默认 fast 档控制成本，辩论与决策类任务默认 deep 档保证推理质量。
- 消融实验中，同一批次的所有 variant 必须使用同一套模型配置（节点覆盖 + 分级默认值均相同），保证对照公平。

## 9. 结构化输出与 Checkpointer

- 每个节点输出定义 Pydantic schema（集中在 `app/schemas.py`），例如：

```python
class FinalDecision(BaseModel):
    action: Literal["买入", "卖出", "观望"]
    confidence: float = Field(ge=0, le=1)
    reasoning: str
```

- 用 `with_structured_output` 或 JSON mode 解析；解析失败按 LLM 调用失败处理（重试 1 次，仍失败则整体失败）。
- LangGraph 使用 `SqliteSaver` checkpointer：一次完整分析含 10+ 次 LLM 调用，中断后从最后成功节点恢复，不整体重跑；运行成功完成后清理该次 checkpoint。

## 10. 错误处理原则

- AkShare 接口超时/无数据 → 该次分析 `status=failed`，返回明确错误信息，不让图带着残缺数据继续跑。
- LLM 调用失败（超时/限流/结构化解析失败）→ 节点级重试 1 次，仍失败则整体分析失败，不做静默降级。
- 辩论轮次达 6 轮仍未收敛 → 强制进入投资经理节点，最终结论中注明"辩论未完全收敛，谨慎参考"。
- 存在未完成的 checkpoint 时优先恢复而非重跑。

## 11. 评估体系

> 设计前提：本系统评估的是"单次决策的质量与校准"，而非"持续策略的资金曲线"。系统无组合、无连续持仓，因此不采用夏普比率/最大回撤等组合指标。按需触发的分析天然是前向评估，无前视偏差。

### 11.1 决策级前向指标

- 每笔决策在 T+5 / T+20 回填实际收益、沪深300 收益、行业指数收益，核心指标为 **alpha（超额收益）**，不用裸收益——牛市全"买入"、熊市全"卖出"不代表判断力。
- **方向命中率**：买入且 alpha_tN > 0 计命中；卖出且 alpha_tN < 0 计命中。
- **"观望"单独评估**：观望决策的 |alpha| 是否显著小于同期方向性决策的 |alpha|（观望正确 = 确实没有明确的方向性机会）。
- 按 T+5 / T+20 分别报告；某项指标样本 < 30 笔时看板显示"样本不足"，不给结论。

### 11.2 置信度校准

- 按 confidence 分桶（0.5-0.6 / 0.6-0.7 / ...），画校准曲线：桶内命中率应随 confidence 单调上升。
- 计算 Brier score。
- 若 confidence 与命中率无相关性，说明该字段无信息量，需迭代投资经理/风控复核的 confidence 生成 prompt。

### 11.3 消融对比

同一批股票、同一时点、同一套模型配置，跑三个 variant，唯一变量是流程组件：

| variant | 流程 |
|---|---|
| `single_llm` | 单 LLM 拿全部原始数据直接给决策 |
| `no_debate` | 四份背景报告 → 投资经理直接决策（跳过辩论与风控复核） |
| `full` | 完整流程（四报告 + 辩论 + 经理 + 风控复核） |

- 对比三组的命中率 / alpha 分布 / 校准，量化回答：辩论机制与多智能体分工分别贡献多少。
- 应对 LLM 随机性：每个决策点每个 variant 跑 3 次，取多数动作作为该点决策；同时记录 **3 次动作一致率** 作为稳定性指标。
- `ablation.py` 的 variant 定义做成可扩展（注册表模式），便于后续增加 `full_no_review`、`full_no_memory` 等单组件消融。

### 11.4 过程与成本指标

- 辩论收敛轮数分布（长期顶满 6 轮说明 Moderator 失效）。
- 单次分析 token 成本与端到端延迟（按 variant / tier 拆分统计）。
- 报告质量：LLM-as-judge 打分（论据是否引用输入数据、逻辑连贯性）+ **幻觉数字自动校验**（`provenance.py`：正则/解析抽取报告中的数字，比对原始数据字段，输出溯源合格率）。

### 11.5 批量评估模式

- 按需分析积累样本太慢，单靠用户触发无法支撑统计结论。
- `batch_runner.py`：每周对固定股票池（沪深300 抽样约 30 只）自动跑三个 variant 的分析，`run_mode=batch/ablation`，结果只入库不面向用户展示。
- 约 3 个月积累 ~360 笔/variant，命中率的置信区间开始有意义。

### 11.6 评估看板

Streamlit 第三页，全部指标由 `eval/metrics.py` 确定性计算：命中率趋势、alpha 分布、校准曲线（含 Brier score）、消融三组对比、收敛轮数直方图、成本/延迟统计、溯源合格率。

## 12. 项目目录结构

```
stock_project/
├── app/
│   ├── agents/            # bull.py, bear.py, fundamental.py, risk.py,
│   │                      # technical.py, sentiment.py, moderator.py,
│   │                      # manager.py, risk_review.py
│   ├── graph.py           # LangGraph StateGraph 组装（含 checkpointer 与 variant 分支）
│   ├── state.py           # 共享 State 定义
│   ├── schemas.py         # 各节点 Pydantic 输出 schema
│   ├── data/
│   │   ├── akshare_client.py   # 封装 AkShare 调用（新闻/财报/K线/指数）
│   │   └── indicators.py       # MA/RSI/MACD 等确定性技术指标计算
│   ├── memory.py          # 历史决策查询与记忆块构造
│   ├── llm_factory.py     # 多 provider + fast/deep 分级
│   ├── db.py              # 三张表读写
│   └── config.py          # 环境变量/配置加载
├── eval/
│   ├── backfill.py        # T+N 收益/基准/alpha 回填任务
│   ├── metrics.py         # 命中率/Brier/校准/一致率（确定性计算）
│   ├── ablation.py        # 三 variant 跑批（variant 注册表，可扩展）
│   ├── provenance.py      # 报告幻觉数字校验
│   └── batch_runner.py    # 每周股票池批量评估
├── ui/
│   └── streamlit_app.py   # 分析页 / 历史页 / 评估看板
├── tests/
│   ├── test_agents/       # mock LLM 的各节点单元测试
│   ├── test_data/         # mock AkShare，指标计算正确性与降级逻辑
│   ├── test_eval/         # 回填与指标计算单元测试
│   └── test_graph.py      # mock 全链路图执行测试
├── docs/superpowers/specs/   # 设计文档（本文档）
├── .env.example
├── requirements.txt
└── README.md              # 含合规免责声明
```

## 13. 测试计划

- **Agent 单元测试**：mock State + mock LLM（假 ChatModel 返回预设文本/JSON），断言 Pydantic schema 校验通过、枚举值合法；风控复核节点专门测"只能降级不能升级"的约束。
- **数据层测试**：mock AkShare 返回的 DataFrame，用已知输入验证 MA/RSI/MACD 计算结果；测试新闻缺失时的降级逻辑。
- **评估层测试**：`metrics.py` 全部用手工构造样本验证（如 10 笔决策 7 中 → 命中率 0.7；构造完美校准/随机 confidence 两组样本验证 Brier 与校准曲线）；`backfill.py` 用 mock 行情验证 alpha 计算与 hit 判定；`provenance.py` 用含幻觉数字的假报告验证能被检出。
- **图执行测试**：mock LLM 按预设脚本回复（模拟"吵 2 轮后收敛 + 风控复核降级一次"），跑完整图，断言辩论轮数、`risk_review.verdict`、SQLite 落库记录、checkpoint 成功清理均符合预期；三个 variant 的图分支各跑一遍。
- **不做**：真实 LLM/真实 AkShare 的集成测试放在 CI 之外，作为手动烟雾测试（网络依赖 + token 成本）。

## 14. 合规声明

本项目为学习与研究用途的多智能体架构实验平台，所有输出仅为模型生成的分析文本，不构成投资建议，不提供实盘交易指令。README 与 UI 页脚均须展示免责声明。

## 15. 已知限制与后续计划

以下事项在最终整体 review 中被识别为真实缺口，但评估后判定为超出本轮修复的合理范围，记录为后续任务，不在本轮实现：

- **Provenance 未接入主流程**：`eval/provenance.py` 的 `check_provenance` 目前只有单测覆盖，未被 `app/pipeline.py` 或任何 UI 页面调用，§11.4 的"溯源合格率"指标暂时算不出来。
- **成本/延迟指标未填充**：`app/pipeline.py` 写入 `analysis_details` 时 `token_cost`/`latency_ms` 恒为 `None`，§11.4 的成本/延迟统计缺少数据来源。
- **评估看板缺少部分图表**：Streamlit 评估看板目前只有命中率/Brier/校准分桶，§11.6 列出的消融三组对比、收敛轮数直方图、alpha 分布、溯源合格率等图表尚未实现。
- **"观望"未单独评估**：§11.1 要求单独评估观望决策的 |alpha| 是否显著小于方向性决策，`eval/metrics.py` 目前只是把观望排除在命中率/Brier计算之外，没有实现这个专门的对比。
- **`datetime.utcnow()` 已废弃**：`app/pipeline.py`、`eval/backfill.py` 等处仍使用已废弃的 `datetime.datetime.utcnow()`，应迁移到 `datetime.now(datetime.UTC)`。
- **真正的跨进程崩溃恢复未实现**：`app/graph.py` 的 checkpointer 能在同一次 `run_analysis` 调用内提供 resume 能力，但每次调用都会生成全新的 `thread_id`，且没有"重试某个特定失败 run_id"的入口，所以真正跨进程崩溃后的恢复目前不可用——这需要一个尚未设计的"恢复指定 run"API，超出本轮修复范围。