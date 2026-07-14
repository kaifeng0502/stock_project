# 多Agent股票辩论分析系统（子项目①）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个可独立运行的 A 股多 Agent 辩论分析系统：拉取新闻/财报/K线 → 四个背景分析师并行产出报告 → 看多/看空动态辩论 → 投资经理决策 → 风控复核 → 落库 + T+N 前向评估 + 消融对比，Streamlit 前端展示。

**Architecture:** LangGraph StateGraph 编排 9 个节点（4 背景分析师并行 fan-in → Bull/Bear 动态收敛辩论循环 → 投资经理 → 风控复核），SqliteSaver 做 checkpoint；数据层用 AkShare；SQLite 存三张表（analysis_runs / analysis_details / decision_outcomes）；LLMFactory 按节点解析 provider/model（节点覆盖优先于 fast/deep 分级默认值）；独立 eval/ 模块做 T+N 回填、指标计算、消融跑批；Streamlit 三页 UI 同进程直接调用后端。

**Tech Stack:** Python, LangGraph, LangChain（DeepSeek/Anthropic/OpenAI 适配器）, AkShare, Pydantic, SQLite（标准库 sqlite3）, Streamlit, pytest。

参考设计文档：`docs/superpowers/specs/2026-07-14-multi-agent-trader-design.md`

## Global Constraints

- 目标市场：A股（股票代码格式如 `600519`）。
- 数据源：AkShare，不写死其他数据源；接口失败或空数据不静默降级为"继续跑"，必须显式标记失败。
- LLM：可插拔 DeepSeek/Anthropic/OpenAI；`LLMFactory.get_llm(node_name)` 解析顺序为「节点级覆盖 `LLM_NODE_<NODE>_PROVIDER/MODEL`」→「tier 默认值 `LLM_TIER_<TIER>_PROVIDER/MODEL`」→都没有则抛 `LLMConfigError`，不使用硬编码默认值。
- Agent 编排：LangGraph `StateGraph` + `SqliteSaver` checkpointer；一次完整分析含 10+ 次 LLM 调用，中断需从最后成功节点恢复。
- **数字归代码，叙述归 LLM**：技术指标（MA/RSI/MACD）、估值比率、收益率、alpha、命中率、校准指标一律由确定性 Python 代码计算；所有 Agent prompt 必须显式声明"只允许引用材料中出现的数字，禁止自行计算或编造数字"。
- **禁止假装回测**：不实现基于历史日期的回测功能，评估只用「真实触发决策 + T+N 事后回填」。
- **失败显式化**：数据拉取失败、LLM 调用/结构化解析失败（重试 1 次后仍失败）均落库为 `status=failed`，不带残缺数据继续执行后续节点。
- **风控复核只能降级/否决**：不可反向提高 `confidence`，不可把观望以外的动作升级。
- 辩论轮次：`debate_round` 达到 6 时无条件强制结束，不受 moderator 判断覆盖。
- 各节点输出使用 Pydantic 结构化 schema（`app/schemas.py`）。
- 合规声明：README 与 Streamlit UI 页脚必须展示"仅用于学习与研究，不构成投资建议，不提供实盘交易指令"。

---

## File Structure

```
stock_project/
├── app/
│   ├── __init__.py
│   ├── config.py              # 环境变量加载
│   ├── state.py                # TraderState TypedDict
│   ├── schemas.py               # 各节点 Pydantic 输出 schema
│   ├── llm_factory.py           # 按节点解析 LLM provider/model
│   ├── db.py                    # 三张表 schema + CRUD
│   ├── memory.py                 # past_decisions 记忆块构造
│   ├── graph.py                  # StateGraph 组装（含 3 个 variant）
│   ├── pipeline.py                # 端到端编排：拉数据→建State→跑图→落库
│   ├── data/
│   │   ├── __init__.py
│   │   ├── akshare_client.py     # AkShare 封装（新闻/财报/K线）
│   │   └── indicators.py          # MA/RSI/MACD 确定性计算
│   └── agents/
│       ├── __init__.py
│       ├── fundamental.py
│       ├── risk.py
│       ├── technical.py
│       ├── sentiment.py
│       ├── bull.py
│       ├── bear.py
│       ├── moderator.py
│       ├── manager.py
│       ├── risk_review.py
│       └── single_llm.py          # single_llm variant 专用节点
├── eval/
│   ├── __init__.py
│   ├── metrics.py                 # 命中率/Brier/校准/一致率
│   ├── provenance.py               # 幻觉数字校验
│   ├── backfill.py                  # T+N 回填任务
│   ├── ablation.py                   # 三 variant 跑批（注册表模式）
│   └── batch_runner.py                # 每周股票池批量评估
├── ui/
│   └── streamlit_app.py           # 分析页 / 历史页 / 评估看板
├── tests/
│   ├── test_config.py
│   ├── test_state_schemas.py
│   ├── test_llm_factory.py
│   ├── test_db.py
│   ├── test_memory.py
│   ├── test_graph.py
│   ├── test_pipeline.py
│   ├── test_data/
│   │   ├── test_indicators.py
│   │   └── test_akshare_client.py
│   ├── test_agents/
│   │   ├── test_fundamental.py
│   │   ├── test_risk.py
│   │   ├── test_technical.py
│   │   ├── test_sentiment.py
│   │   ├── test_bull.py
│   │   ├── test_bear.py
│   │   ├── test_moderator.py
│   │   ├── test_manager.py
│   │   ├── test_risk_review.py
│   │   └── test_single_llm.py
│   └── test_eval/
│       ├── test_metrics.py
│       ├── test_provenance.py
│       ├── test_backfill.py
│       ├── test_ablation.py
│       └── test_batch_runner.py
├── docs/superpowers/specs/2026-07-14-multi-agent-trader-design.md   # 已有
├── .env.example
├── requirements.txt
└── README.md
```

---

### Task 1: 项目脚手架 + 配置加载

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `app/__init__.py`
- Create: `app/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `app.config.DB_PATH: str`, `app.config.CHECKPOINT_PATH: str`（模块级常量，供后续所有任务读取）

- [ ] **Step 1: 写 requirements.txt 和 .env.example**

`requirements.txt`:
```
langgraph
langchain
langchain-deepseek
langchain-anthropic
langchain-openai
akshare
pandas
pydantic
streamlit
python-dotenv
pytest
pytest-mock
```

`.env.example`:
```
# 分级默认值（多数节点用这个）
LLM_TIER_FAST_PROVIDER=deepseek
LLM_TIER_FAST_MODEL=deepseek-chat
LLM_TIER_DEEP_PROVIDER=deepseek
LLM_TIER_DEEP_MODEL=deepseek-reasoner

# 节点级覆盖（可选，示例：给 Bull/Bear 换更强模型）
# LLM_NODE_BULL_PROVIDER=anthropic
# LLM_NODE_BULL_MODEL=claude-sonnet-5
# LLM_NODE_BEAR_PROVIDER=anthropic
# LLM_NODE_BEAR_MODEL=claude-sonnet-5

DEEPSEEK_API_KEY=
ANTHROPIC_API_KEY=
OPENAI_API_KEY=

TRADER_DB_PATH=trader.db
TRADER_CHECKPOINT_PATH=checkpoints.db
```

- [ ] **Step 2: 写失败的测试**

```python
# tests/test_config.py
import importlib
import os

def test_config_reads_env_overrides(monkeypatch):
    monkeypatch.setenv("TRADER_DB_PATH", "/tmp/custom.db")
    monkeypatch.setenv("TRADER_CHECKPOINT_PATH", "/tmp/custom_ckpt.db")
    import app.config as config
    importlib.reload(config)
    assert config.DB_PATH == "/tmp/custom.db"
    assert config.CHECKPOINT_PATH == "/tmp/custom_ckpt.db"
```

- [ ] **Step 3: 运行确认失败**

Run: `pytest tests/test_config.py -v`
Expected: FAIL（`ModuleNotFoundError: No module named 'app'` 或 `app.config`）

- [ ] **Step 4: 实现 app/config.py**

```python
# app/__init__.py
```

```python
# app/config.py
import os
from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.environ.get("TRADER_DB_PATH", "trader.db")
CHECKPOINT_PATH = os.environ.get("TRADER_CHECKPOINT_PATH", "checkpoints.db")
```

- [ ] **Step 5: 运行确认通过**

Run: `pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add requirements.txt .env.example app/__init__.py app/config.py tests/test_config.py
git commit -m "chore: project scaffolding and env config loading"
```

---

### Task 2: State 与 Pydantic Schemas

**Files:**
- Create: `app/state.py`
- Create: `app/schemas.py`
- Test: `tests/test_state_schemas.py`

**Interfaces:**
- Produces:
  - `app.schemas.FundamentalReport(valuation_summary: str, profitability_trend: str, industry_position: str)`
  - `app.schemas.RiskReport(risk_points: list[str])`
  - `app.schemas.TechnicalReport(trend_summary: str, signals: list[str])`
  - `app.schemas.SentimentReport(events: list[str], sentiment: Literal["利多","利空","中性"], intensity: float[0,1], data_sufficient: bool)`
  - `app.schemas.DebateTurn(round: int, role: Literal["bull","bear"], content: str)`
  - `app.schemas.PreliminaryDecision(action: Literal["买入","卖出","观望"], confidence: float[0,1], reasoning: str)`
  - `app.schemas.RiskReview(verdict: Literal["通过","下调","否决"], comments: str)`
  - `app.schemas.FinalDecision(action: Literal["买入","卖出","观望"], confidence: float[0,1], reasoning: str)`
  - `app.state.TraderState`（TypedDict，字段见下）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_state_schemas.py
import pytest
from pydantic import ValidationError
from app.schemas import SentimentReport, FinalDecision, DebateTurn

def test_sentiment_report_rejects_out_of_range_intensity():
    with pytest.raises(ValidationError):
        SentimentReport(events=["业绩预告"], sentiment="利多", intensity=1.5)

def test_final_decision_rejects_invalid_action():
    with pytest.raises(ValidationError):
        FinalDecision(action="加仓", confidence=0.5, reasoning="x")

def test_debate_turn_valid_roundtrip():
    turn = DebateTurn(round=1, role="bull", content="估值合理")
    assert turn.role == "bull"
    assert turn.round == 1
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_state_schemas.py -v`
Expected: FAIL（`ModuleNotFoundError: No module named 'app.schemas'`）

- [ ] **Step 3: 实现 app/schemas.py 和 app/state.py**

```python
# app/schemas.py
from typing import Literal
from pydantic import BaseModel, Field


class FundamentalReport(BaseModel):
    valuation_summary: str
    profitability_trend: str
    industry_position: str


class RiskReport(BaseModel):
    risk_points: list[str]


class TechnicalReport(BaseModel):
    trend_summary: str
    signals: list[str]


class SentimentReport(BaseModel):
    events: list[str]
    sentiment: Literal["利多", "利空", "中性"]
    intensity: float = Field(ge=0, le=1)
    data_sufficient: bool = True


class DebateTurn(BaseModel):
    round: int
    role: Literal["bull", "bear"]
    content: str


class PreliminaryDecision(BaseModel):
    action: Literal["买入", "卖出", "观望"]
    confidence: float = Field(ge=0, le=1)
    reasoning: str


class RiskReview(BaseModel):
    verdict: Literal["通过", "下调", "否决"]
    comments: str


class FinalDecision(BaseModel):
    action: Literal["买入", "卖出", "观望"]
    confidence: float = Field(ge=0, le=1)
    reasoning: str
```

```python
# app/state.py
from typing import TypedDict, Optional
from app.schemas import (
    FundamentalReport, RiskReport, TechnicalReport, SentimentReport,
    DebateTurn, PreliminaryDecision, RiskReview, FinalDecision,
)


class TraderState(TypedDict, total=False):
    stock_code: str
    stock_name: str
    raw_news: list[dict]
    financial_data: dict
    price_history: list[dict]
    indicators: dict
    fundamental_report: FundamentalReport
    risk_report: RiskReport
    technical_report: TechnicalReport
    sentiment_report: SentimentReport
    past_decisions: Optional[str]
    debate_history: list[DebateTurn]
    debate_round: int
    should_continue_debate: bool
    preliminary_decision: PreliminaryDecision
    risk_review: RiskReview
    final_decision: FinalDecision
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_state_schemas.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/state.py app/schemas.py tests/test_state_schemas.py
git commit -m "feat: define shared TraderState and node output schemas"
```

---

### Task 3: LLMFactory（按节点解析模型配置）

**Files:**
- Create: `app/llm_factory.py`
- Test: `tests/test_llm_factory.py`

**Interfaces:**
- Consumes: 环境变量 `LLM_NODE_<NODE>_PROVIDER/MODEL`、`LLM_TIER_<TIER>_PROVIDER/MODEL`
- Produces:
  - `app.llm_factory.NODE_TIERS: dict[str, str]`
  - `app.llm_factory.LLMConfigError(RuntimeError)`
  - `app.llm_factory._resolve(node_name: str) -> tuple[str, str]`（provider, model）
  - `app.llm_factory.get_llm(node_name: str) -> BaseChatModel`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_llm_factory.py
import pytest
from app.llm_factory import _resolve, get_llm, LLMConfigError

def test_node_override_takes_priority(monkeypatch):
    monkeypatch.setenv("LLM_NODE_BULL_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_NODE_BULL_MODEL", "claude-sonnet-5")
    monkeypatch.setenv("LLM_TIER_DEEP_PROVIDER", "deepseek")
    monkeypatch.setenv("LLM_TIER_DEEP_MODEL", "deepseek-reasoner")
    assert _resolve("bull") == ("anthropic", "claude-sonnet-5")

def test_falls_back_to_tier_default(monkeypatch):
    monkeypatch.delenv("LLM_NODE_BULL_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_NODE_BULL_MODEL", raising=False)
    monkeypatch.setenv("LLM_TIER_DEEP_PROVIDER", "deepseek")
    monkeypatch.setenv("LLM_TIER_DEEP_MODEL", "deepseek-reasoner")
    assert _resolve("bull") == ("deepseek", "deepseek-reasoner")

def test_raises_when_nothing_configured(monkeypatch):
    for key in ("LLM_NODE_BULL_PROVIDER", "LLM_NODE_BULL_MODEL",
                "LLM_TIER_DEEP_PROVIDER", "LLM_TIER_DEEP_MODEL"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(LLMConfigError):
        _resolve("bull")

def test_get_llm_raises_for_unsupported_provider(monkeypatch):
    monkeypatch.setenv("LLM_NODE_BULL_PROVIDER", "not-a-real-provider")
    monkeypatch.setenv("LLM_NODE_BULL_MODEL", "x")
    with pytest.raises(LLMConfigError):
        get_llm("bull")
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_llm_factory.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 实现 app/llm_factory.py**

```python
# app/llm_factory.py
import os

NODE_TIERS = {
    "fundamental": "fast",
    "risk": "fast",
    "technical": "fast",
    "sentiment": "fast",
    "bull": "deep",
    "bear": "deep",
    "moderator": "fast",
    "manager": "deep",
    "risk_review": "deep",
    "single_llm": "deep",
}


class LLMConfigError(RuntimeError):
    pass


def _resolve(node_name: str) -> tuple[str, str]:
    node_key = node_name.upper()
    provider = os.environ.get(f"LLM_NODE_{node_key}_PROVIDER")
    model = os.environ.get(f"LLM_NODE_{node_key}_MODEL")
    if provider and model:
        return provider, model

    tier = NODE_TIERS.get(node_name)
    if tier is None:
        raise LLMConfigError(f"Unknown node: {node_name}")

    tier_key = tier.upper()
    provider = os.environ.get(f"LLM_TIER_{tier_key}_PROVIDER")
    model = os.environ.get(f"LLM_TIER_{tier_key}_MODEL")
    if provider and model:
        return provider, model

    raise LLMConfigError(
        f"No LLM config for node '{node_name}': set LLM_NODE_{node_key}_PROVIDER/MODEL "
        f"or LLM_TIER_{tier_key}_PROVIDER/MODEL"
    )


def get_llm(node_name: str):
    provider, model = _resolve(node_name)
    if provider == "deepseek":
        from langchain_deepseek import ChatDeepSeek
        return ChatDeepSeek(model=model)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model)
    raise LLMConfigError(f"Unsupported provider: {provider}")
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_llm_factory.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/llm_factory.py tests/test_llm_factory.py
git commit -m "feat: per-node LLM config resolution with tier fallback"
```

---

### Task 4: SQLite 数据层（三张表 schema + CRUD）

**Files:**
- Create: `app/db.py`
- Test: `tests/test_db.py`

**Interfaces:**
- Produces:
  - `app.db.get_conn(db_path: str) -> ContextManager[sqlite3.Connection]`
  - `app.db.insert_run(conn, *, stock_code, stock_name, created_at, final_action, confidence, run_mode, variant, status) -> int`
  - `app.db.insert_details(conn, run_id, **fields) -> None`
  - `app.db.insert_pending_outcome(conn, run_id, action, confidence, decided_at) -> None`
  - `app.db.fetch_recent_outcomes(conn, stock_code: str, limit: int = 5) -> list[sqlite3.Row]`
  - `app.db.fetch_pending_outcomes(conn, older_than_days: int) -> list[sqlite3.Row]`
  - `app.db.update_outcome_backfill(conn, run_id, **fields) -> None`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_db.py
from app.db import (
    get_conn, insert_run, insert_details, insert_pending_outcome,
    fetch_recent_outcomes, fetch_pending_outcomes, update_outcome_backfill,
)

def test_insert_and_fetch_recent_outcomes(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(
            conn, stock_code="600519", stock_name="贵州茅台", created_at="2026-05-10T00:00:00",
            final_action="买入", confidence=0.8, run_mode="user", variant="full", status="success",
        )
        insert_details(conn, run_id, fundamental_report="F", risk_report="R",
                        technical_report="T", sentiment_report="S",
                        debate_history=[{"round": 1, "role": "bull", "content": "x"}],
                        preliminary_decision={"action": "买入", "confidence": 0.8, "reasoning": "y"},
                        risk_review={"verdict": "通过", "comments": "ok"},
                        reasoning="y", token_cost=100.0, latency_ms=2000.0, debate_rounds=1)
        insert_pending_outcome(conn, run_id, "买入", 0.8, "2026-05-10T00:00:00")
        update_outcome_backfill(conn, run_id, alpha_t20=-0.042, hit_t20=0, backfilled_at="2026-06-10T00:00:00")

    with get_conn(db_path) as conn:
        rows = fetch_recent_outcomes(conn, "600519", limit=5)
        assert len(rows) == 1
        assert rows[0]["alpha_t20"] == -0.042

def test_fetch_pending_outcomes_filters_by_age(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(
            conn, stock_code="000001", stock_name="平安银行", created_at="2000-01-01T00:00:00",
            final_action="观望", confidence=0.5, run_mode="user", variant="full", status="success",
        )
        insert_pending_outcome(conn, run_id, "观望", 0.5, "2000-01-01T00:00:00")

    with get_conn(db_path) as conn:
        pending = fetch_pending_outcomes(conn, older_than_days=20)
        assert len(pending) == 1
        assert pending[0]["stock_code"] == "000001"
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_db.py -v`
Expected: FAIL（`ModuleNotFoundError: No module named 'app.db'`）

- [ ] **Step 3: 实现 app/db.py**

```python
# app/db.py
import json
import sqlite3
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS analysis_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stock_code TEXT NOT NULL,
    stock_name TEXT,
    created_at TEXT NOT NULL,
    final_action TEXT,
    confidence REAL,
    run_mode TEXT NOT NULL,
    variant TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS analysis_details (
    run_id INTEGER PRIMARY KEY REFERENCES analysis_runs(id),
    fundamental_report TEXT, risk_report TEXT, technical_report TEXT, sentiment_report TEXT,
    debate_history TEXT, preliminary_decision TEXT, risk_review TEXT,
    reasoning TEXT, token_cost REAL, latency_ms REAL, debate_rounds INTEGER
);
CREATE TABLE IF NOT EXISTS decision_outcomes (
    run_id INTEGER PRIMARY KEY REFERENCES analysis_runs(id),
    action TEXT, confidence REAL, decided_at TEXT,
    t5_return REAL, t20_return REAL,
    benchmark_t5 REAL, benchmark_t20 REAL,
    industry_t5 REAL, industry_t20 REAL,
    alpha_t5 REAL, alpha_t20 REAL,
    hit_t5 INTEGER, hit_t20 INTEGER,
    backfilled_at TEXT
);
"""


@contextmanager
def get_conn(db_path: str):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def insert_run(conn, *, stock_code, stock_name, created_at, final_action,
                confidence, run_mode, variant, status) -> int:
    cur = conn.execute(
        "INSERT INTO analysis_runs "
        "(stock_code, stock_name, created_at, final_action, confidence, run_mode, variant, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (stock_code, stock_name, created_at, final_action, confidence, run_mode, variant, status),
    )
    return cur.lastrowid


def insert_details(conn, run_id, **fields):
    columns = ", ".join(fields.keys())
    placeholders = ", ".join(["?"] * len(fields))
    values = [json.dumps(v) if isinstance(v, (list, dict)) else v for v in fields.values()]
    conn.execute(
        f"INSERT INTO analysis_details (run_id, {columns}) VALUES (?, {placeholders})",
        (run_id, *values),
    )


def insert_pending_outcome(conn, run_id, action, confidence, decided_at):
    conn.execute(
        "INSERT INTO decision_outcomes (run_id, action, confidence, decided_at) VALUES (?, ?, ?, ?)",
        (run_id, action, confidence, decided_at),
    )


def fetch_recent_outcomes(conn, stock_code: str, limit: int = 5):
    return conn.execute(
        "SELECT r.created_at, o.action, o.confidence, o.alpha_t20, d.reasoning "
        "FROM analysis_runs r "
        "JOIN decision_outcomes o ON o.run_id = r.id "
        "LEFT JOIN analysis_details d ON d.run_id = r.id "
        "WHERE r.stock_code = ? AND o.backfilled_at IS NOT NULL "
        "ORDER BY r.created_at DESC LIMIT ?",
        (stock_code, limit),
    ).fetchall()


def fetch_pending_outcomes(conn, older_than_days: int):
    return conn.execute(
        "SELECT o.run_id AS run_id, r.stock_code AS stock_code, o.decided_at AS decided_at "
        "FROM decision_outcomes o "
        "JOIN analysis_runs r ON r.id = o.run_id "
        "WHERE o.backfilled_at IS NULL "
        "AND julianday('now') - julianday(o.decided_at) >= ?",
        (older_than_days,),
    ).fetchall()


def update_outcome_backfill(conn, run_id, **fields):
    columns = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(
        f"UPDATE decision_outcomes SET {columns} WHERE run_id = ?",
        (*fields.values(), run_id),
    )
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_db.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/db.py tests/test_db.py
git commit -m "feat: SQLite schema and CRUD for runs/details/outcomes"
```

---

### Task 5: 技术指标计算（确定性代码，禁止 LLM 计算）

**Files:**
- Create: `app/data/__init__.py`
- Create: `app/data/indicators.py`
- Test: `tests/test_data/__init__.py`
- Test: `tests/test_data/test_indicators.py`

**Interfaces:**
- Produces:
  - `app.data.indicators.moving_average(prices: list[float], window: int) -> list[float | None]`
  - `app.data.indicators.rsi(prices: list[float], window: int = 14) -> list[float | None]`
  - `app.data.indicators.macd(prices: list[float], fast=12, slow=26, signal=9) -> dict`
  - `app.data.indicators.compute_indicators(price_history: list[dict]) -> dict`（`price_history` 每项含 `close`, `volume`）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_data/test_indicators.py
from app.data.indicators import moving_average, compute_indicators

def test_moving_average_known_values():
    prices = [1, 2, 3, 4, 5]
    result = moving_average(prices, window=3)
    assert result[:2] == [None, None]
    assert result[2] == 2.0
    assert result[3] == 3.0
    assert result[4] == 4.0

def test_compute_indicators_shape():
    price_history = [
        {"close": float(10 + i), "volume": float(1000 + i * 10)} for i in range(30)
    ]
    result = compute_indicators(price_history)
    assert "ma5" in result and "ma20" in result and "rsi14" in result and "macd" in result
    assert len(result["ma5"]) == 30
    assert result["volume_trend"] in ("上升", "平稳/下降")
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_data/test_indicators.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 实现**

```python
# app/data/__init__.py
```

```python
# tests/test_data/__init__.py
```

```python
# app/data/indicators.py
import pandas as pd


def moving_average(prices: list[float], window: int) -> list[float | None]:
    s = pd.Series(prices)
    ma = s.rolling(window=window).mean()
    return [None if pd.isna(v) else round(float(v), 4) for v in ma]


def rsi(prices: list[float], window: int = 14) -> list[float | None]:
    s = pd.Series(prices)
    delta = s.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    result = 100 - (100 / (1 + rs))
    return [None if pd.isna(v) else round(float(v), 2) for v in result]


def macd(prices: list[float], fast: int = 12, slow: int = 26, signal: int = 9) -> dict:
    s = pd.Series(prices)
    ema_fast = s.ewm(span=fast, adjust=False).mean()
    ema_slow = s.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return {
        "macd": [round(float(v), 4) for v in macd_line],
        "signal": [round(float(v), 4) for v in signal_line],
        "histogram": [round(float(v), 4) for v in histogram],
    }


def compute_indicators(price_history: list[dict]) -> dict:
    closes = [row["close"] for row in price_history]
    volumes = [row["volume"] for row in price_history]
    recent_avg = sum(volumes[-6:-1]) / 5 if len(volumes) >= 6 else None
    volume_trend = "上升" if recent_avg and volumes[-1] > recent_avg else "平稳/下降"
    return {
        "ma5": moving_average(closes, 5),
        "ma20": moving_average(closes, 20),
        "rsi14": rsi(closes, 14),
        "macd": macd(closes),
        "volume_trend": volume_trend,
    }
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_data/test_indicators.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/data/__init__.py app/data/indicators.py tests/test_data/__init__.py tests/test_data/test_indicators.py
git commit -m "feat: deterministic MA/RSI/MACD indicator calculation"
```

---

### Task 6: AkShare 数据客户端封装

**Files:**
- Create: `app/data/akshare_client.py`
- Test: `tests/test_data/test_akshare_client.py`

**Interfaces:**
- Produces:
  - `app.data.akshare_client.DataFetchError(RuntimeError)`
  - `app.data.akshare_client.fetch_news(stock_code: str, limit: int = 20) -> list[dict]`
  - `app.data.akshare_client.fetch_financial_data(stock_code: str) -> dict`
  - `app.data.akshare_client.fetch_price_history(stock_code: str, months: int = 6) -> list[dict]`（每项 `{"date": str, "close": float, "volume": float}`）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_data/test_akshare_client.py
import pandas as pd
import pytest
import app.data.akshare_client as client
from app.data.akshare_client import fetch_news, fetch_financial_data, fetch_price_history, DataFetchError

def test_fetch_news_returns_records(monkeypatch):
    df = pd.DataFrame([{"title": "标题1", "content": "内容1"}])
    monkeypatch.setattr(client.ak, "stock_news_em", lambda symbol: df)
    result = fetch_news("600519", limit=10)
    assert result == [{"title": "标题1", "content": "内容1"}]

def test_fetch_news_returns_empty_list_when_no_data(monkeypatch):
    monkeypatch.setattr(client.ak, "stock_news_em", lambda symbol: pd.DataFrame())
    assert fetch_news("600519") == []

def test_fetch_financial_data_raises_on_empty(monkeypatch):
    monkeypatch.setattr(client.ak, "stock_financial_abstract", lambda symbol: pd.DataFrame())
    with pytest.raises(DataFetchError):
        fetch_financial_data("600519")

def test_fetch_price_history_maps_columns(monkeypatch):
    df = pd.DataFrame([
        {"日期": "2026-01-01", "收盘": 100.0, "成交量": 5000.0},
        {"日期": "2026-01-02", "收盘": 101.0, "成交量": 5200.0},
    ])
    monkeypatch.setattr(client.ak, "stock_zh_a_hist", lambda symbol, period, adjust: df)
    result = fetch_price_history("600519", months=1)
    assert result[0] == {"date": "2026-01-01", "close": 100.0, "volume": 5000.0}

def test_fetch_price_history_raises_on_exception(monkeypatch):
    def boom(symbol, period, adjust):
        raise ValueError("network error")
    monkeypatch.setattr(client.ak, "stock_zh_a_hist", boom)
    with pytest.raises(DataFetchError):
        fetch_price_history("600519")
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_data/test_akshare_client.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 实现 app/data/akshare_client.py**

```python
# app/data/akshare_client.py
import akshare as ak


class DataFetchError(RuntimeError):
    pass


def fetch_news(stock_code: str, limit: int = 20) -> list[dict]:
    try:
        df = ak.stock_news_em(symbol=stock_code)
    except Exception as exc:
        raise DataFetchError(f"news fetch failed for {stock_code}: {exc}") from exc
    if df is None or df.empty:
        return []
    return df.head(limit).to_dict("records")


def fetch_financial_data(stock_code: str) -> dict:
    try:
        df = ak.stock_financial_abstract(symbol=stock_code)
    except Exception as exc:
        raise DataFetchError(f"financial data fetch failed for {stock_code}: {exc}") from exc
    if df is None or df.empty:
        raise DataFetchError(f"no financial data for {stock_code}")
    return df.to_dict("records")[0]


def fetch_price_history(stock_code: str, months: int = 6) -> list[dict]:
    try:
        df = ak.stock_zh_a_hist(symbol=stock_code, period="daily", adjust="qfq")
    except Exception as exc:
        raise DataFetchError(f"price history fetch failed for {stock_code}: {exc}") from exc
    if df is None or df.empty:
        raise DataFetchError(f"no price history for {stock_code}")
    df = df.tail(months * 21)
    return [
        {"date": str(row["日期"]), "close": float(row["收盘"]), "volume": float(row["成交量"])}
        for _, row in df.iterrows()
    ]
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_data/test_akshare_client.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/data/akshare_client.py tests/test_data/test_akshare_client.py
git commit -m "feat: AkShare client wrapper with explicit failure on missing data"
```

---

### Task 7: 基本面分析师 Agent

**Files:**
- Create: `app/agents/__init__.py`
- Create: `app/agents/fundamental.py`
- Test: `tests/test_agents/__init__.py`
- Test: `tests/test_agents/test_fundamental.py`

**Interfaces:**
- Consumes: `app.llm_factory.get_llm`, `app.schemas.FundamentalReport`
- Produces: `app.agents.fundamental.run(state: dict) -> dict`（返回 `{"fundamental_report": FundamentalReport}`）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_agents/test_fundamental.py
import app.agents.fundamental as fundamental
from app.schemas import FundamentalReport

class FakeStructuredLLM:
    def __init__(self, report):
        self._report = report
    def invoke(self, prompt):
        assert "只允许引用" in prompt or "禁止自行计算" in prompt
        return self._report

class FakeLLM:
    def __init__(self, report):
        self._report = report
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._report)

def test_fundamental_run_returns_report(monkeypatch):
    canned = FundamentalReport(
        valuation_summary="PE处于历史中位数",
        profitability_trend="营收增速放缓",
        industry_position="行业龙头",
    )
    monkeypatch.setattr(fundamental, "get_llm", lambda node: FakeLLM(canned))
    state = {"financial_data": {"pe": 25.3, "roe": 0.18}}
    result = fundamental.run(state)
    assert result == {"fundamental_report": canned}
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_agents/test_fundamental.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 实现**

```python
# app/agents/__init__.py
```

```python
# tests/test_agents/__init__.py
```

```python
# app/agents/fundamental.py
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
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_agents/test_fundamental.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/agents/__init__.py app/agents/fundamental.py tests/test_agents/__init__.py tests/test_agents/test_fundamental.py
git commit -m "feat: fundamental analyst agent node"
```

---

### Task 8: 风控分析师 Agent

**Files:**
- Create: `app/agents/risk.py`
- Test: `tests/test_agents/test_risk.py`

**Interfaces:**
- Consumes: `app.llm_factory.get_llm`, `app.schemas.RiskReport`
- Produces: `app.agents.risk.run(state: dict) -> dict`（返回 `{"risk_report": RiskReport}`；输入 `financial_data` + `raw_news`，不依赖 `sentiment_report`，保持与三个分析师并行、无依赖顺序）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_agents/test_risk.py
import app.agents.risk as risk
from app.schemas import RiskReport

class FakeStructuredLLM:
    def __init__(self, report):
        self._report = report
    def invoke(self, prompt):
        return self._report

class FakeLLM:
    def __init__(self, report):
        self._report = report
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._report)

def test_risk_run_uses_financial_data_and_raw_news_only(monkeypatch):
    canned = RiskReport(risk_points=["商誉减值风险", "行业政策收紧"])
    captured = {}
    def fake_get_llm(node):
        assert node == "risk"
        return FakeLLM(canned)
    monkeypatch.setattr(risk, "get_llm", fake_get_llm)
    state = {"financial_data": {"goodwill": 1e8}, "raw_news": [{"title": "监管新规"}]}
    result = risk.run(state)
    assert result == {"risk_report": canned}
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_agents/test_risk.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 app/agents/risk.py**

```python
# app/agents/risk.py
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
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_agents/test_risk.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/agents/risk.py tests/test_agents/test_risk.py
git commit -m "feat: risk analyst agent node (reads raw_news directly, no cross-analyst dependency)"
```

---

### Task 9: 技术面分析师 Agent

**Files:**
- Create: `app/agents/technical.py`
- Test: `tests/test_agents/test_technical.py`

**Interfaces:**
- Consumes: `app.llm_factory.get_llm`, `app.schemas.TechnicalReport`
- Produces: `app.agents.technical.run(state: dict) -> dict`（输入 `state["indicators"]`，只解读不计算）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_agents/test_technical.py
import app.agents.technical as technical
from app.schemas import TechnicalReport

class FakeStructuredLLM:
    def __init__(self, report):
        self._report = report
    def invoke(self, prompt):
        return self._report

class FakeLLM:
    def __init__(self, report):
        self._report = report
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._report)

def test_technical_run_reads_precomputed_indicators(monkeypatch):
    canned = TechnicalReport(trend_summary="短期均线上穿", signals=["MA5上穿MA20", "RSI处于中性区间"])
    monkeypatch.setattr(technical, "get_llm", lambda node: FakeLLM(canned))
    state = {"indicators": {"ma5": [10.0, 10.2], "rsi14": [55.0]}}
    result = technical.run(state)
    assert result == {"technical_report": canned}
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_agents/test_technical.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 app/agents/technical.py**

```python
# app/agents/technical.py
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
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_agents/test_technical.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/agents/technical.py tests/test_agents/test_technical.py
git commit -m "feat: technical analyst agent node (interprets precomputed indicators only)"
```

---

### Task 10: 新闻/情绪分析师 Agent

**Files:**
- Create: `app/agents/sentiment.py`
- Test: `tests/test_agents/test_sentiment.py`

**Interfaces:**
- Consumes: `app.llm_factory.get_llm`, `app.schemas.SentimentReport`
- Produces: `app.agents.sentiment.run(state: dict) -> dict`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_agents/test_sentiment.py
import app.agents.sentiment as sentiment
from app.schemas import SentimentReport

class FakeStructuredLLM:
    def __init__(self, report):
        self._report = report
    def invoke(self, prompt):
        return self._report

class FakeLLM:
    def __init__(self, report):
        self._report = report
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._report)

def test_sentiment_run_returns_report(monkeypatch):
    canned = SentimentReport(events=["业绩预告超预期"], sentiment="利多", intensity=0.7)
    monkeypatch.setattr(sentiment, "get_llm", lambda node: FakeLLM(canned))
    state = {"raw_news": [{"title": "业绩预告"}]}
    result = sentiment.run(state)
    assert result == {"sentiment_report": canned}

def test_sentiment_run_flags_insufficient_news(monkeypatch):
    canned = SentimentReport(events=[], sentiment="中性", intensity=0.0, data_sufficient=False)
    monkeypatch.setattr(sentiment, "get_llm", lambda node: FakeLLM(canned))
    result = sentiment.run({"raw_news": []})
    assert result["sentiment_report"].data_sufficient is False
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_agents/test_sentiment.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 app/agents/sentiment.py**

```python
# app/agents/sentiment.py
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
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_agents/test_sentiment.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/agents/sentiment.py tests/test_agents/test_sentiment.py
git commit -m "feat: news/sentiment analyst agent node"
```

---

### Task 11: 看多 Bull Agent

**Files:**
- Create: `app/agents/bull.py`
- Test: `tests/test_agents/test_bull.py`

**Interfaces:**
- Consumes: `app.llm_factory.get_llm`, `app.schemas.DebateTurn`
- Produces: `app.agents.bull.run(state: dict) -> dict`（返回 `{"debate_history": list[DebateTurn]}`，在原有历史后追加一条 `role="bull"` 的记录，`round = state.get("debate_round", 0) + 1`）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_agents/test_bull.py
import app.agents.bull as bull

class FakeMessage:
    def __init__(self, content):
        self.content = content

class FakeLLM:
    def __init__(self, content):
        self._content = content
    def invoke(self, prompt):
        return FakeMessage(self._content)

def test_bull_appends_first_round_turn(monkeypatch):
    monkeypatch.setattr(bull, "get_llm", lambda node: FakeLLM("估值合理，业绩超预期"))
    state = {
        "fundamental_report": "F", "risk_report": "R",
        "technical_report": "T", "sentiment_report": "S",
        "debate_history": [], "debate_round": 0,
    }
    result = bull.run(state)
    history = result["debate_history"]
    assert len(history) == 1
    assert history[0].role == "bull"
    assert history[0].round == 1
    assert history[0].content == "估值合理，业绩超预期"

def test_bull_appends_to_existing_history(monkeypatch):
    monkeypatch.setattr(bull, "get_llm", lambda node: FakeLLM("反驳看空观点"))
    from app.schemas import DebateTurn
    existing = [DebateTurn(round=1, role="bull", content="x"), DebateTurn(round=1, role="bear", content="y")]
    state = {
        "fundamental_report": "F", "risk_report": "R",
        "technical_report": "T", "sentiment_report": "S",
        "debate_history": existing, "debate_round": 1,
    }
    result = bull.run(state)
    assert len(result["debate_history"]) == 3
    assert result["debate_history"][-1].round == 2
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_agents/test_bull.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 app/agents/bull.py**

```python
# app/agents/bull.py
from app.llm_factory import get_llm
from app.schemas import DebateTurn

PROMPT = """你是看多分析师（Bull）。基于以下背景材料和辩论历史，提出/强化你的看多论点。
如果看空已经发言，需要针对性反驳其上一轮论点。只允许引用材料中出现的数字，禁止自行计算或编造数字。

基本面报告：{fundamental_report}
风控报告：{risk_report}
技术面报告：{technical_report}
情绪报告：{sentiment_report}

辩论历史：
{debate_history}
"""


def _format_history(history: list[DebateTurn]) -> str:
    if not history:
        return "（尚无辩论历史，这是第一轮）"
    return "\n".join(f"[第{t.round}轮 {t.role}] {t.content}" for t in history)


def run(state: dict) -> dict:
    llm = get_llm("bull")
    history = state.get("debate_history", [])
    prompt = PROMPT.format(
        fundamental_report=state["fundamental_report"],
        risk_report=state["risk_report"],
        technical_report=state["technical_report"],
        sentiment_report=state["sentiment_report"],
        debate_history=_format_history(history),
    )
    content = llm.invoke(prompt).content
    round_no = state.get("debate_round", 0) + 1
    turn = DebateTurn(round=round_no, role="bull", content=content)
    return {"debate_history": history + [turn]}
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_agents/test_bull.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/agents/bull.py tests/test_agents/test_bull.py
git commit -m "feat: bull debate agent node"
```

---

### Task 12: 看空 Bear Agent

**Files:**
- Create: `app/agents/bear.py`
- Test: `tests/test_agents/test_bear.py`

**Interfaces:**
- Consumes: 同 Task 11
- Produces: `app.agents.bear.run(state: dict) -> dict`（结构与 bull 对称，`role="bear"`，`round` 与本轮 bull 相同，即 `state.get("debate_round", 0) + 1`）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_agents/test_bear.py
import app.agents.bear as bear
from app.schemas import DebateTurn

class FakeMessage:
    def __init__(self, content):
        self.content = content

class FakeLLM:
    def __init__(self, content):
        self._content = content
    def invoke(self, prompt):
        return FakeMessage(self._content)

def test_bear_appends_same_round_as_bull(monkeypatch):
    monkeypatch.setattr(bear, "get_llm", lambda node: FakeLLM("估值过高，增速放缓"))
    existing = [DebateTurn(round=1, role="bull", content="x")]
    state = {
        "fundamental_report": "F", "risk_report": "R",
        "technical_report": "T", "sentiment_report": "S",
        "debate_history": existing, "debate_round": 0,
    }
    result = bear.run(state)
    history = result["debate_history"]
    assert len(history) == 2
    assert history[-1].role == "bear"
    assert history[-1].round == 1
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_agents/test_bear.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 app/agents/bear.py**

```python
# app/agents/bear.py
from app.llm_factory import get_llm
from app.schemas import DebateTurn

PROMPT = """你是看空分析师（Bear）。基于以下背景材料和辩论历史，提出/强化你的看空论点，
针对性反驳看多本轮论点。只允许引用材料中出现的数字，禁止自行计算或编造数字。

基本面报告：{fundamental_report}
风控报告：{risk_report}
技术面报告：{technical_report}
情绪报告：{sentiment_report}

辩论历史：
{debate_history}
"""


def _format_history(history: list[DebateTurn]) -> str:
    if not history:
        return "（尚无辩论历史，这是第一轮）"
    return "\n".join(f"[第{t.round}轮 {t.role}] {t.content}" for t in history)


def run(state: dict) -> dict:
    llm = get_llm("bear")
    history = state.get("debate_history", [])
    prompt = PROMPT.format(
        fundamental_report=state["fundamental_report"],
        risk_report=state["risk_report"],
        technical_report=state["technical_report"],
        sentiment_report=state["sentiment_report"],
        debate_history=_format_history(history),
    )
    content = llm.invoke(prompt).content
    round_no = state.get("debate_round", 0) + 1
    turn = DebateTurn(round=round_no, role="bear", content=content)
    return {"debate_history": history + [turn]}
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_agents/test_bear.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/agents/bear.py tests/test_agents/test_bear.py
git commit -m "feat: bear debate agent node"
```

---

### Task 13: 收敛判断 Moderator Agent

**Files:**
- Create: `app/agents/moderator.py`
- Test: `tests/test_agents/test_moderator.py`

**Interfaces:**
- Consumes: `app.llm_factory.get_llm`
- Produces:
  - `app.agents.moderator.MAX_ROUNDS: int = 6`
  - `app.agents.moderator.run(state: dict) -> dict`（返回 `{"debate_round": int, "should_continue_debate": bool}`；`debate_round` 达到 `MAX_ROUNDS` 时强制 `should_continue_debate=False` 且不调用 LLM）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_agents/test_moderator.py
import app.agents.moderator as moderator
from app.schemas import DebateTurn

class FakeCheck:
    def __init__(self, should_continue):
        self.should_continue = should_continue
        self.reason = "test"

class FakeStructuredLLM:
    def __init__(self, should_continue):
        self._should_continue = should_continue
    def invoke(self, prompt):
        return FakeCheck(self._should_continue)

class FakeLLM:
    def __init__(self, should_continue):
        self._should_continue = should_continue
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._should_continue)

def test_moderator_continues_when_llm_says_so(monkeypatch):
    monkeypatch.setattr(moderator, "get_llm", lambda node: FakeLLM(True))
    state = {"debate_history": [DebateTurn(round=1, role="bull", content="x")], "debate_round": 0}
    result = moderator.run(state)
    assert result == {"debate_round": 1, "should_continue_debate": True}

def test_moderator_forces_stop_at_max_rounds_without_calling_llm(monkeypatch):
    def fail_if_called(node):
        raise AssertionError("LLM should not be called at max rounds")
    monkeypatch.setattr(moderator, "get_llm", fail_if_called)
    state = {"debate_history": [], "debate_round": moderator.MAX_ROUNDS - 1}
    result = moderator.run(state)
    assert result == {"debate_round": moderator.MAX_ROUNDS, "should_continue_debate": False}
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_agents/test_moderator.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 app/agents/moderator.py**

```python
# app/agents/moderator.py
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
        return {"debate_round": current_round, "should_continue_debate": False}

    history = state["debate_history"]
    history_text = "\n".join(f"[第{t.round}轮 {t.role}] {t.content}" for t in history)
    llm = get_llm("moderator").with_structured_output(ConvergenceCheck)
    check = llm.invoke(PROMPT.format(debate_history=history_text))
    return {"debate_round": current_round, "should_continue_debate": check.should_continue}
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_agents/test_moderator.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/agents/moderator.py tests/test_agents/test_moderator.py
git commit -m "feat: debate convergence moderator with hard 6-round cutoff"
```

---

### Task 14: 记忆/反思注入

**Files:**
- Create: `app/memory.py`
- Test: `tests/test_memory.py`

**Interfaces:**
- Consumes: `app.db.get_conn`, `app.db.fetch_recent_outcomes`
- Produces: `app.memory.build_past_decisions(stock_code: str, db_path: str, limit: int = 5) -> str | None`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_memory.py
import app.memory as memory
from app.db import get_conn, insert_run, insert_pending_outcome, update_outcome_backfill

def test_build_past_decisions_returns_none_when_no_history(tmp_path):
    db_path = str(tmp_path / "test.db")
    result = memory.build_past_decisions("600519", db_path)
    assert result is None

def test_build_past_decisions_formats_hit_and_miss(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id_1 = insert_run(conn, stock_code="600519", stock_name="贵州茅台", created_at="2026-05-10T00:00:00",
                               final_action="买入", confidence=0.8, run_mode="user", variant="full", status="success")
        insert_pending_outcome(conn, run_id_1, "买入", 0.8, "2026-05-10T00:00:00")
        update_outcome_backfill(conn, run_id_1, alpha_t20=-0.042, hit_t20=0, backfilled_at="2026-06-10T00:00:00")

        run_id_2 = insert_run(conn, stock_code="600519", stock_name="贵州茅台", created_at="2026-04-01T00:00:00",
                               final_action="卖出", confidence=0.6, run_mode="user", variant="full", status="success")
        insert_pending_outcome(conn, run_id_2, "卖出", 0.6, "2026-04-01T00:00:00")
        update_outcome_backfill(conn, run_id_2, alpha_t20=-0.03, hit_t20=1, backfilled_at="2026-05-01T00:00:00")

    result = memory.build_past_decisions("600519", db_path)
    assert "错误" in result
    assert "正确" in result
    assert "2026-05-10" in result
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_memory.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 app/memory.py**

```python
# app/memory.py
from app.db import get_conn, fetch_recent_outcomes


def _judge(action: str, alpha: float | None) -> str:
    if alpha is None:
        return "待验证"
    if action == "买入":
        return "正确" if alpha > 0 else "错误"
    if action == "卖出":
        return "正确" if alpha < 0 else "错误"
    return "参考"


def build_past_decisions(stock_code: str, db_path: str, limit: int = 5) -> str | None:
    with get_conn(db_path) as conn:
        rows = fetch_recent_outcomes(conn, stock_code, limit)
    if not rows:
        return None

    lines = []
    for row in rows:
        judged = _judge(row["action"], row["alpha_t20"])
        alpha_text = f"{row['alpha_t20']:.2%}" if row["alpha_t20"] is not None else "未知"
        lines.append(
            f"[{row['created_at']}] 决策={row['action']} conf={row['confidence']:.2f} "
            f"→ T+20 alpha={alpha_text}（{judged}）。当时理由摘要：{row['reasoning']}"
        )
    return "\n".join(lines)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_memory.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/memory.py tests/test_memory.py
git commit -m "feat: memory/reflection block built from past decision outcomes"
```

---

### Task 15: 投资经理 Agent

**Files:**
- Create: `app/agents/manager.py`
- Test: `tests/test_agents/test_manager.py`

**Interfaces:**
- Consumes: `app.llm_factory.get_llm`, `app.schemas.PreliminaryDecision`
- Produces: `app.agents.manager.run(state: dict) -> dict`（返回 `{"preliminary_decision": PreliminaryDecision}`；`past_decisions` 为 `None` 时 prompt 中不出现记忆段落）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_agents/test_manager.py
import app.agents.manager as manager
from app.schemas import PreliminaryDecision, DebateTurn

class FakeStructuredLLM:
    def __init__(self, decision):
        self._decision = decision
    def invoke(self, prompt):
        self.last_prompt = prompt
        return self._decision

class FakeLLM:
    def __init__(self, decision):
        self._decision = decision
        self.structured = None
    def with_structured_output(self, schema):
        self.structured = FakeStructuredLLM(self._decision)
        return self.structured

def test_manager_uses_memory_when_present(monkeypatch):
    canned = PreliminaryDecision(action="买入", confidence=0.75, reasoning="辩论后看多占优")
    fake_llm = FakeLLM(canned)
    monkeypatch.setattr(manager, "get_llm", lambda node: fake_llm)
    state = {
        "fundamental_report": "F", "risk_report": "R", "technical_report": "T", "sentiment_report": "S",
        "debate_history": [DebateTurn(round=1, role="bull", content="x")],
        "past_decisions": "[2026-05-10] 决策=买入 conf=0.8 → T+20 alpha=-4.20%（错误）。当时理由摘要：...",
    }
    result = manager.run(state)
    assert result == {"preliminary_decision": canned}
    assert "错误" in fake_llm.structured.last_prompt

def test_manager_omits_memory_section_when_none(monkeypatch):
    canned = PreliminaryDecision(action="观望", confidence=0.5, reasoning="信息不足")
    fake_llm = FakeLLM(canned)
    monkeypatch.setattr(manager, "get_llm", lambda node: fake_llm)
    state = {
        "fundamental_report": "F", "risk_report": "R", "technical_report": "T", "sentiment_report": "S",
        "debate_history": [], "past_decisions": None,
    }
    manager.run(state)
    assert "暂无历史决策" in fake_llm.structured.last_prompt
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_agents/test_manager.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 app/agents/manager.py**

```python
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
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_agents/test_manager.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/agents/manager.py tests/test_agents/test_manager.py
git commit -m "feat: investment manager agent node with memory injection"
```

---

### Task 16: 风控复核 Agent（只能降级/否决）

**Files:**
- Create: `app/agents/risk_review.py`
- Test: `tests/test_agents/test_risk_review.py`

**Interfaces:**
- Consumes: `app.llm_factory.get_llm`, `app.schemas.RiskReview`, `app.schemas.FinalDecision`
- Produces: `app.agents.risk_review.run(state: dict) -> dict`（返回 `{"risk_review": RiskReview, "final_decision": FinalDecision}`；`final_decision.confidence` 永远 `<= preliminary_decision.confidence`）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_agents/test_risk_review.py
import app.agents.risk_review as risk_review
from app.schemas import PreliminaryDecision, RiskReview

class FakeStructuredLLM:
    def __init__(self, review):
        self._review = review
    def invoke(self, prompt):
        return self._review

class FakeLLM:
    def __init__(self, review):
        self._review = review
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._review)

def test_pass_verdict_keeps_decision_unchanged(monkeypatch):
    monkeypatch.setattr(risk_review, "get_llm", lambda node: FakeLLM(RiskReview(verdict="通过", comments="论据充分")))
    state = {
        "preliminary_decision": PreliminaryDecision(action="买入", confidence=0.8, reasoning="x"),
        "risk_report": "R", "sentiment_report": "S",
    }
    result = risk_review.run(state)
    assert result["final_decision"].action == "买入"
    assert result["final_decision"].confidence == 0.8

def test_downgrade_verdict_never_increases_confidence(monkeypatch):
    monkeypatch.setattr(risk_review, "get_llm", lambda node: FakeLLM(RiskReview(verdict="下调", comments="风险被低估")))
    state = {
        "preliminary_decision": PreliminaryDecision(action="买入", confidence=0.8, reasoning="x"),
        "risk_report": "R", "sentiment_report": "S",
    }
    result = risk_review.run(state)
    assert result["final_decision"].action == "买入"
    assert result["final_decision"].confidence < 0.8

def test_veto_verdict_forces_watch_and_caps_confidence(monkeypatch):
    monkeypatch.setattr(risk_review, "get_llm", lambda node: FakeLLM(RiskReview(verdict="否决", comments="重大风险未被覆盖")))
    state = {
        "preliminary_decision": PreliminaryDecision(action="买入", confidence=0.9, reasoning="x"),
        "risk_report": "R", "sentiment_report": "S",
    }
    result = risk_review.run(state)
    assert result["final_decision"].action == "观望"
    assert result["final_decision"].confidence <= 0.3
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_agents/test_risk_review.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 app/agents/risk_review.py**

```python
# app/agents/risk_review.py
from app.llm_factory import get_llm
from app.schemas import RiskReview, FinalDecision

PROMPT = """你是风控复核员，站在否决者立场审查投资经理的初步决策。
你只能维持或调低结论，禁止提高 confidence，禁止让"观望"变成有方向性的动作。

初步决策：{preliminary_decision}
风控报告：{risk_report}
情绪报告：{sentiment_report}
"""


def run(state: dict) -> dict:
    prelim = state["preliminary_decision"]
    llm = get_llm("risk_review").with_structured_output(RiskReview)
    review = llm.invoke(PROMPT.format(
        preliminary_decision=prelim,
        risk_report=state["risk_report"],
        sentiment_report=state["sentiment_report"],
    ))

    if review.verdict == "否决":
        final = FinalDecision(action="观望", confidence=min(prelim.confidence, 0.3), reasoning=review.comments)
    elif review.verdict == "下调":
        final = FinalDecision(action=prelim.action, confidence=round(prelim.confidence * 0.7, 4), reasoning=review.comments)
    else:
        final = FinalDecision(action=prelim.action, confidence=prelim.confidence, reasoning=review.comments)

    return {"risk_review": review, "final_decision": final}
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_agents/test_risk_review.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/agents/risk_review.py tests/test_agents/test_risk_review.py
git commit -m "feat: risk review agent that can only downgrade or veto"
```

---

### Task 17: Single-LLM Agent（消融变量专用）

**Files:**
- Create: `app/agents/single_llm.py`
- Test: `tests/test_agents/test_single_llm.py`

**Interfaces:**
- Consumes: `app.llm_factory.get_llm`, `app.schemas.FinalDecision`
- Produces: `app.agents.single_llm.run(state: dict) -> dict`（返回 `{"final_decision": FinalDecision}`，输入原始数据，不经过任何分析师/辩论/复核）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_agents/test_single_llm.py
import app.agents.single_llm as single_llm
from app.schemas import FinalDecision

class FakeStructuredLLM:
    def __init__(self, decision):
        self._decision = decision
    def invoke(self, prompt):
        return self._decision

class FakeLLM:
    def __init__(self, decision):
        self._decision = decision
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._decision)

def test_single_llm_run_returns_final_decision_directly(monkeypatch):
    canned = FinalDecision(action="观望", confidence=0.4, reasoning="信息有限，暂不给方向性建议")
    monkeypatch.setattr(single_llm, "get_llm", lambda node: FakeLLM(canned))
    state = {"financial_data": {"pe": 20}, "indicators": {"ma5": [1.0]}, "raw_news": []}
    result = single_llm.run(state)
    assert result == {"final_decision": canned}
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_agents/test_single_llm.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 app/agents/single_llm.py**

```python
# app/agents/single_llm.py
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
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_agents/test_single_llm.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/agents/single_llm.py tests/test_agents/test_single_llm.py
git commit -m "feat: single-LLM agent node for ablation baseline"
```

---

### Task 18: LangGraph 图组装（三个 variant + checkpointer）

**Files:**
- Create: `app/graph.py`
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: 全部 `app/agents/*.py` 的 `run` 函数、`app.state.TraderState`
- Produces:
  - `app.graph.build_graph(variant: str = "full") -> StateGraph`
  - `app.graph.compile_graph(variant: str = "full", checkpoint_path: str = "checkpoints.db")`（返回已编译、带 `SqliteSaver` 的 graph app）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_graph.py
from app.graph import compile_graph
import app.agents.fundamental as fundamental
import app.agents.risk as risk
import app.agents.technical as technical
import app.agents.sentiment as sentiment
import app.agents.bull as bull
import app.agents.bear as bear
import app.agents.moderator as moderator
import app.agents.manager as manager
import app.agents.risk_review as risk_review
import app.agents.single_llm as single_llm


def _install_fake_full_flow(monkeypatch):
    monkeypatch.setattr(fundamental, "run", lambda state: {"fundamental_report": "F"})
    monkeypatch.setattr(risk, "run", lambda state: {"risk_report": "R"})
    monkeypatch.setattr(technical, "run", lambda state: {"technical_report": "T"})
    monkeypatch.setattr(sentiment, "run", lambda state: {"sentiment_report": "S"})

    def fake_bull(state):
        history = state.get("debate_history", [])
        return {"debate_history": history + [{"round": state.get("debate_round", 0) + 1, "role": "bull", "content": "b"}]}

    def fake_bear(state):
        history = state.get("debate_history", [])
        return {"debate_history": history + [{"round": state.get("debate_round", 0) + 1, "role": "bear", "content": "b"}]}

    def fake_moderator(state):
        round_ = state.get("debate_round", 0) + 1
        return {"debate_round": round_, "should_continue_debate": round_ < 2}

    monkeypatch.setattr(bull, "run", fake_bull)
    monkeypatch.setattr(bear, "run", fake_bear)
    monkeypatch.setattr(moderator, "run", fake_moderator)
    monkeypatch.setattr(manager, "run", lambda state: {"preliminary_decision": {"action": "买入", "confidence": 0.8, "reasoning": "r"}})
    monkeypatch.setattr(risk_review, "run", lambda state: {
        "risk_review": {"verdict": "通过", "comments": "ok"},
        "final_decision": {"action": "买入", "confidence": 0.8, "reasoning": "r"},
    })


def test_full_graph_converges_after_two_rounds(monkeypatch, tmp_path):
    _install_fake_full_flow(monkeypatch)
    app = compile_graph(variant="full", checkpoint_path=str(tmp_path / "ckpt.db"))
    result = app.invoke(
        {"stock_code": "600519", "debate_history": [], "debate_round": 0},
        config={"configurable": {"thread_id": "t1"}},
    )
    assert result["debate_round"] == 2
    assert result["final_decision"]["action"] == "买入"
    assert len(result["debate_history"]) == 4  # 2轮 * (bull+bear)


def test_no_debate_variant_skips_bull_bear(monkeypatch, tmp_path):
    _install_fake_full_flow(monkeypatch)
    app = compile_graph(variant="no_debate", checkpoint_path=str(tmp_path / "ckpt2.db"))
    result = app.invoke(
        {"stock_code": "600519", "debate_history": [], "debate_round": 0},
        config={"configurable": {"thread_id": "t2"}},
    )
    assert result["debate_history"] == []
    assert result["final_decision"]["action"] == "买入"


def test_single_llm_variant_bypasses_everything(monkeypatch, tmp_path):
    monkeypatch.setattr(single_llm, "run", lambda state: {"final_decision": {"action": "观望", "confidence": 0.4, "reasoning": "r"}})
    app = compile_graph(variant="single_llm", checkpoint_path=str(tmp_path / "ckpt3.db"))
    result = app.invoke({"stock_code": "600519"}, config={"configurable": {"thread_id": "t3"}})
    assert result["final_decision"]["action"] == "观望"
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_graph.py -v`
Expected: FAIL（`ModuleNotFoundError: No module named 'app.graph'`）

- [ ] **Step 3: 实现 app/graph.py**

```python
# app/graph.py
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from app.state import TraderState
from app.agents import (
    fundamental, risk, technical, sentiment,
    bull, bear, moderator, manager, risk_review, single_llm,
)

ANALYSTS = ("fundamental", "risk", "technical", "sentiment")
ANALYST_MODULES = {
    "fundamental": fundamental, "risk": risk, "technical": technical, "sentiment": sentiment,
}


def _should_continue(state: TraderState) -> str:
    return "bull" if state.get("should_continue_debate") else "manager"


def build_graph(variant: str = "full") -> StateGraph:
    graph = StateGraph(TraderState)

    if variant == "single_llm":
        graph.add_node("single_llm", single_llm.run)
        graph.add_edge(START, "single_llm")
        graph.add_edge("single_llm", END)
        return graph

    for name in ANALYSTS:
        graph.add_node(name, ANALYST_MODULES[name].run)
        graph.add_edge(START, name)

    graph.add_node("manager", manager.run)
    graph.add_node("risk_review", risk_review.run)
    graph.add_edge("manager", "risk_review")
    graph.add_edge("risk_review", END)

    if variant == "no_debate":
        for name in ANALYSTS:
            graph.add_edge(name, "manager")
        return graph

    # variant == "full"
    graph.add_node("bull", bull.run)
    graph.add_node("bear", bear.run)
    graph.add_node("moderator", moderator.run)

    for name in ANALYSTS:
        graph.add_edge(name, "bull")

    graph.add_edge("bull", "bear")
    graph.add_edge("bear", "moderator")
    graph.add_conditional_edges("moderator", _should_continue, {"bull": "bull", "manager": "manager"})
    return graph


def compile_graph(variant: str = "full", checkpoint_path: str = "checkpoints.db"):
    graph = build_graph(variant)
    saver = SqliteSaver.from_conn_string(checkpoint_path)
    return graph.compile(checkpointer=saver)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_graph.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/graph.py tests/test_graph.py
git commit -m "feat: assemble LangGraph StateGraph for full/no_debate/single_llm variants"
```

---

### Task 19: 端到端编排 Pipeline

**Files:**
- Create: `app/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `app.data.akshare_client.*`, `app.data.indicators.compute_indicators`, `app.memory.build_past_decisions`, `app.graph.compile_graph`, `app.db.*`
- Produces: `app.pipeline.run_analysis(stock_code: str, stock_name: str, db_path: str, checkpoint_path: str, variant: str = "full", run_mode: str = "user") -> dict`（返回 `{"status": "success"|"failed", "run_id": int, ...}`）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_pipeline.py
import app.pipeline as pipeline
from app.data.akshare_client import DataFetchError
from app.schemas import FinalDecision
from app.db import get_conn

def test_run_analysis_success_persists_all_tables(monkeypatch, tmp_path):
    db_path = str(tmp_path / "test.db")
    ckpt_path = str(tmp_path / "ckpt.db")

    monkeypatch.setattr(pipeline, "fetch_news", lambda code: [{"title": "n"}])
    monkeypatch.setattr(pipeline, "fetch_financial_data", lambda code: {"pe": 20})
    monkeypatch.setattr(pipeline, "fetch_price_history", lambda code: [{"close": 10.0, "volume": 100.0}] * 30)
    monkeypatch.setattr(pipeline, "build_past_decisions", lambda code, db_path, limit=5: None)

    final = FinalDecision(action="买入", confidence=0.8, reasoning="r")

    class FakeApp:
        def invoke(self, state, config):
            return {**state, "fundamental_report": "F", "risk_report": "R",
                     "technical_report": "T", "sentiment_report": "S",
                     "debate_history": [], "debate_round": 2, "final_decision": final}

    monkeypatch.setattr(pipeline, "compile_graph", lambda variant, checkpoint_path: FakeApp())

    result = pipeline.run_analysis("600519", "贵州茅台", db_path=db_path, checkpoint_path=ckpt_path)

    assert result["status"] == "success"
    with get_conn(db_path) as conn:
        run_row = conn.execute("SELECT * FROM analysis_runs WHERE id = ?", (result["run_id"],)).fetchone()
        assert run_row["final_action"] == "买入"
        details_row = conn.execute("SELECT * FROM analysis_details WHERE run_id = ?", (result["run_id"],)).fetchone()
        assert details_row is not None
        outcome_row = conn.execute("SELECT * FROM decision_outcomes WHERE run_id = ?", (result["run_id"],)).fetchone()
        assert outcome_row["backfilled_at"] is None


def test_run_analysis_marks_failed_on_data_fetch_error(monkeypatch, tmp_path):
    db_path = str(tmp_path / "test.db")
    ckpt_path = str(tmp_path / "ckpt.db")

    def boom(code):
        raise DataFetchError("no data")

    monkeypatch.setattr(pipeline, "fetch_news", lambda code: [])
    monkeypatch.setattr(pipeline, "fetch_financial_data", boom)
    monkeypatch.setattr(pipeline, "fetch_price_history", lambda code: [])

    result = pipeline.run_analysis("999999", "未知股票", db_path=db_path, checkpoint_path=ckpt_path)

    assert result["status"] == "failed"
    with get_conn(db_path) as conn:
        run_row = conn.execute("SELECT * FROM analysis_runs WHERE id = ?", (result["run_id"],)).fetchone()
        assert run_row["status"] == "failed"
        details_row = conn.execute("SELECT * FROM analysis_details WHERE run_id = ?", (result["run_id"],)).fetchone()
        assert details_row is None
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_pipeline.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 app/pipeline.py**

```python
# app/pipeline.py
import datetime

from app.data.akshare_client import fetch_news, fetch_financial_data, fetch_price_history, DataFetchError
from app.data.indicators import compute_indicators
from app.memory import build_past_decisions
from app.graph import compile_graph
from app.db import get_conn, insert_run, insert_details, insert_pending_outcome


def _to_jsonable(value):
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    return value


def run_analysis(stock_code: str, stock_name: str, db_path: str, checkpoint_path: str,
                  variant: str = "full", run_mode: str = "user") -> dict:
    created_at = datetime.datetime.utcnow().isoformat()

    try:
        raw_news = fetch_news(stock_code)
        financial_data = fetch_financial_data(stock_code)
        price_history = fetch_price_history(stock_code)
    except DataFetchError as exc:
        with get_conn(db_path) as conn:
            run_id = insert_run(
                conn, stock_code=stock_code, stock_name=stock_name, created_at=created_at,
                final_action=None, confidence=None, run_mode=run_mode, variant=variant, status="failed",
            )
        return {"status": "failed", "error": str(exc), "run_id": run_id}

    indicators = compute_indicators(price_history)
    past_decisions = build_past_decisions(stock_code, db_path)

    initial_state = {
        "stock_code": stock_code, "stock_name": stock_name,
        "raw_news": raw_news, "financial_data": financial_data,
        "price_history": price_history, "indicators": indicators,
        "past_decisions": past_decisions, "debate_history": [], "debate_round": 0,
    }

    app = compile_graph(variant=variant, checkpoint_path=checkpoint_path)
    result = app.invoke(initial_state, config={"configurable": {"thread_id": f"{stock_code}-{created_at}"}})

    final = result["final_decision"]
    final_action = final["action"] if isinstance(final, dict) else final.action
    final_confidence = final["confidence"] if isinstance(final, dict) else final.confidence
    final_reasoning = final["reasoning"] if isinstance(final, dict) else final.reasoning

    with get_conn(db_path) as conn:
        run_id = insert_run(
            conn, stock_code=stock_code, stock_name=stock_name, created_at=created_at,
            final_action=final_action, confidence=final_confidence,
            run_mode=run_mode, variant=variant, status="success",
        )
        insert_details(
            conn, run_id,
            fundamental_report=_to_jsonable(result.get("fundamental_report")),
            risk_report=_to_jsonable(result.get("risk_report")),
            technical_report=_to_jsonable(result.get("technical_report")),
            sentiment_report=_to_jsonable(result.get("sentiment_report")),
            debate_history=_to_jsonable(result.get("debate_history", [])),
            preliminary_decision=_to_jsonable(result.get("preliminary_decision")),
            risk_review=_to_jsonable(result.get("risk_review")),
            reasoning=final_reasoning, token_cost=None, latency_ms=None,
            debate_rounds=result.get("debate_round", 0),
        )
        insert_pending_outcome(conn, run_id, final_action, final_confidence, created_at)

    return {"status": "success", "run_id": run_id, "final_decision": final}
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/pipeline.py tests/test_pipeline.py
git commit -m "feat: end-to-end analysis pipeline (fetch, graph run, persist)"
```

---

### Task 20: 评估指标计算

**Files:**
- Create: `eval/__init__.py`
- Create: `eval/metrics.py`
- Test: `tests/test_eval/__init__.py`
- Test: `tests/test_eval/test_metrics.py`

**Interfaces:**
- Produces:
  - `eval.metrics.hit_rate(rows: list[dict], horizon: str) -> float | None`
  - `eval.metrics.brier_score(rows: list[dict], horizon: str) -> float | None`
  - `eval.metrics.calibration_buckets(rows: list[dict], horizon: str, bucket_size: float = 0.1) -> dict`
  - `eval.metrics.consistency_rate(action_runs: list[str]) -> float`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_eval/test_metrics.py
from eval.metrics import hit_rate, brier_score, consistency_rate

def _make_rows(n_hit, n_miss):
    rows = []
    for _ in range(n_hit):
        rows.append({"action": "买入", "confidence": 0.8, "alpha_t20": 0.05})
    for _ in range(n_miss):
        rows.append({"action": "买入", "confidence": 0.8, "alpha_t20": -0.02})
    return rows

def test_hit_rate_below_sample_threshold_returns_none():
    rows = _make_rows(5, 2)
    assert hit_rate(rows, "t20") is None

def test_hit_rate_computes_correct_ratio_above_threshold():
    rows = _make_rows(21, 9)
    assert hit_rate(rows, "t20") == 0.7

def test_brier_score_perfect_calibration_is_zero():
    rows = [{"action": "买入", "confidence": 1.0, "alpha_t20": 0.03} for _ in range(30)]
    assert brier_score(rows, "t20") == 0.0

def test_consistency_rate_majority_ratio():
    assert consistency_rate(["买入", "买入", "卖出"]) == 2 / 3

def test_consistency_rate_empty_list_is_zero():
    assert consistency_rate([]) == 0.0
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_eval/test_metrics.py -v`
Expected: FAIL

- [ ] **Step 3: 实现**

```python
# eval/__init__.py
```

```python
# tests/test_eval/__init__.py
```

```python
# eval/metrics.py
MIN_SAMPLE_SIZE = 30


def _directional_rows(rows: list[dict], horizon: str) -> list[dict]:
    alpha_key = f"alpha_{horizon}"
    return [r for r in rows if r["action"] in ("买入", "卖出") and r.get(alpha_key) is not None]


def hit_rate(rows: list[dict], horizon: str) -> float | None:
    directional = _directional_rows(rows, horizon)
    if len(directional) < MIN_SAMPLE_SIZE:
        return None
    alpha_key = f"alpha_{horizon}"
    hits = sum(1 for r in directional if (r[alpha_key] > 0) == (r["action"] == "买入"))
    return hits / len(directional)


def brier_score(rows: list[dict], horizon: str) -> float | None:
    directional = _directional_rows(rows, horizon)
    if len(directional) < MIN_SAMPLE_SIZE:
        return None
    alpha_key = f"alpha_{horizon}"
    total = 0.0
    for r in directional:
        outcome = 1.0 if (r[alpha_key] > 0) == (r["action"] == "买入") else 0.0
        total += (r["confidence"] - outcome) ** 2
    return total / len(directional)


def calibration_buckets(rows: list[dict], horizon: str, bucket_size: float = 0.1) -> dict:
    alpha_key = f"alpha_{horizon}"
    buckets: dict[str, list[int]] = {}
    for r in _directional_rows(rows, horizon):
        bucket_start = int(r["confidence"] / bucket_size) * bucket_size
        key = f"{bucket_start:.1f}-{bucket_start + bucket_size:.1f}"
        hit = 1 if (r[alpha_key] > 0) == (r["action"] == "买入") else 0
        buckets.setdefault(key, []).append(hit)
    return {k: (sum(v) / len(v) if len(v) >= MIN_SAMPLE_SIZE else None) for k, v in buckets.items()}


def consistency_rate(action_runs: list[str]) -> float:
    if not action_runs:
        return 0.0
    majority = max(set(action_runs), key=action_runs.count)
    return action_runs.count(majority) / len(action_runs)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_eval/test_metrics.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/__init__.py eval/metrics.py tests/test_eval/__init__.py tests/test_eval/test_metrics.py
git commit -m "feat: hit rate, Brier score, calibration, consistency metrics"
```

---

### Task 21: 报告幻觉数字校验（Provenance）

**Files:**
- Create: `eval/provenance.py`
- Test: `tests/test_eval/test_provenance.py`

**Interfaces:**
- Produces:
  - `eval.provenance.extract_numbers(text: str) -> set[str]`
  - `eval.provenance.check_provenance(report_text: str, source_fields: dict) -> dict`（返回 `{"total": int, "grounded": int, "rate": float | None, "ungrounded": list[str]}`）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_eval/test_provenance.py
from eval.provenance import check_provenance

def test_check_provenance_flags_hallucinated_number():
    report_text = "该股票PE为15.3倍，预计明年增速达到99.9%。"
    source_fields = {"pe": "15.3", "roe": "0.18"}
    result = check_provenance(report_text, source_fields)
    assert "99.9%" in result["ungrounded"]
    assert "15.3" not in result["ungrounded"]
    assert result["total"] == 2
    assert result["grounded"] == 1

def test_check_provenance_no_numbers_returns_none_rate():
    result = check_provenance("整体估值合理，无明显风险。", {"pe": "15.3"})
    assert result["total"] == 0
    assert result["rate"] is None
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_eval/test_provenance.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 eval/provenance.py**

```python
# eval/provenance.py
import re

NUMBER_PATTERN = re.compile(r"-?\d+\.?\d*%?")


def extract_numbers(text: str) -> set[str]:
    return set(NUMBER_PATTERN.findall(text))


def check_provenance(report_text: str, source_fields: dict) -> dict:
    source_numbers: set[str] = set()
    for value in source_fields.values():
        source_numbers |= extract_numbers(str(value))

    report_numbers = extract_numbers(report_text)
    if not report_numbers:
        return {"total": 0, "grounded": 0, "rate": None, "ungrounded": []}

    grounded = [n for n in report_numbers if n in source_numbers]
    ungrounded = [n for n in report_numbers if n not in source_numbers]
    return {
        "total": len(report_numbers),
        "grounded": len(grounded),
        "rate": len(grounded) / len(report_numbers),
        "ungrounded": ungrounded,
    }
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_eval/test_provenance.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/provenance.py tests/test_eval/test_provenance.py
git commit -m "feat: hallucinated-number provenance check for agent reports"
```

---

### Task 22: T+N 回填任务

**Files:**
- Create: `eval/backfill.py`
- Test: `tests/test_eval/test_backfill.py`

**Interfaces:**
- Consumes: `app.data.akshare_client.fetch_price_history`, `app.db.get_conn/fetch_pending_outcomes/update_outcome_backfill`
- Produces: `eval.backfill.backfill_due_outcomes(db_path: str, industry_index_map: dict[str, str]) -> int`（返回更新的记录数）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_eval/test_backfill.py
import datetime
import eval.backfill as backfill
from app.db import get_conn, insert_run, insert_pending_outcome

def _iso_days_ago(days):
    return (datetime.datetime.utcnow() - datetime.timedelta(days=days)).isoformat()

def test_backfill_updates_due_outcomes(monkeypatch, tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(conn, stock_code="600519", stock_name="贵州茅台", created_at=_iso_days_ago(25),
                             final_action="买入", confidence=0.8, run_mode="user", variant="full", status="success")
        insert_pending_outcome(conn, run_id, "买入", 0.8, _iso_days_ago(25))

    stock_hist = [{"date": f"d{i}", "close": 100.0 + i, "volume": 1000.0} for i in range(30)]
    bench_hist = [{"date": f"d{i}", "close": 100.0 + i * 0.5, "volume": 1000.0} for i in range(30)]

    def fake_fetch_price_history(code, months=2):
        if code == "600519":
            return stock_hist
        if code == "000300":
            return bench_hist
        raise AssertionError(f"unexpected code {code}")

    monkeypatch.setattr(backfill, "fetch_price_history", fake_fetch_price_history)

    updated = backfill.backfill_due_outcomes(db_path, industry_index_map={})

    assert updated == 1
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM decision_outcomes WHERE run_id = ?", (run_id,)).fetchone()
        assert row["backfilled_at"] is not None
        assert row["alpha_t20"] is not None
        assert row["hit_t20"] in (0, 1)


def test_backfill_skips_outcomes_not_yet_due(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(conn, stock_code="600519", stock_name="贵州茅台", created_at=_iso_days_ago(2),
                             final_action="买入", confidence=0.8, run_mode="user", variant="full", status="success")
        insert_pending_outcome(conn, run_id, "买入", 0.8, _iso_days_ago(2))

    updated = backfill.backfill_due_outcomes(db_path, industry_index_map={})
    assert updated == 0
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_eval/test_backfill.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 eval/backfill.py**

```python
# eval/backfill.py
import datetime

from app.data.akshare_client import fetch_price_history, DataFetchError
from app.db import get_conn, fetch_pending_outcomes, update_outcome_backfill

BENCHMARK_CODE = "000300"


def _return_over(price_history: list[dict], days: int) -> float | None:
    if len(price_history) <= days:
        return None
    start = price_history[0]["close"]
    end = price_history[days]["close"]
    return (end - start) / start


def backfill_due_outcomes(db_path: str, industry_index_map: dict[str, str]) -> int:
    updated = 0
    with get_conn(db_path) as conn:
        pending = fetch_pending_outcomes(conn, older_than_days=20)
        for row in pending:
            stock_code, run_id = row["stock_code"], row["run_id"]
            try:
                stock_hist = fetch_price_history(stock_code, months=2)
                bench_hist = fetch_price_history(BENCHMARK_CODE, months=2)
            except DataFetchError:
                continue

            t5, t20 = _return_over(stock_hist, 5), _return_over(stock_hist, 20)
            b5, b20 = _return_over(bench_hist, 5), _return_over(bench_hist, 20)
            if t20 is None or b20 is None:
                continue

            industry_code = industry_index_map.get(stock_code)
            i5 = i20 = None
            if industry_code:
                try:
                    industry_hist = fetch_price_history(industry_code, months=2)
                    i5, i20 = _return_over(industry_hist, 5), _return_over(industry_hist, 20)
                except DataFetchError:
                    pass

            alpha_t5 = (t5 - b5) if (t5 is not None and b5 is not None) else None
            alpha_t20 = t20 - b20

            update_outcome_backfill(
                conn, run_id,
                t5_return=t5, t20_return=t20, benchmark_t5=b5, benchmark_t20=b20,
                industry_t5=i5, industry_t20=i20,
                alpha_t5=alpha_t5, alpha_t20=alpha_t20,
                hit_t5=int(alpha_t5 > 0) if alpha_t5 is not None else None,
                hit_t20=int(alpha_t20 > 0),
                backfilled_at=datetime.datetime.utcnow().isoformat(),
            )
            updated += 1
    return updated
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_eval/test_backfill.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/backfill.py tests/test_eval/test_backfill.py
git commit -m "feat: T+N return/alpha backfill task"
```

---

### Task 23: 消融跑批（Variant 注册表）

**Files:**
- Create: `eval/ablation.py`
- Test: `tests/test_eval/test_ablation.py`

**Interfaces:**
- Consumes: `app.pipeline.run_analysis`, `eval.metrics.consistency_rate`
- Produces:
  - `eval.ablation.VARIANT_REGISTRY: dict[str, str]`
  - `eval.ablation.run_ablation_for_stock(stock_code: str, stock_name: str, db_path: str, checkpoint_path: str, repeats: int = 3) -> dict`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_eval/test_ablation.py
import eval.ablation as ablation

def test_run_ablation_calls_each_variant_repeats_times(monkeypatch):
    call_log = []

    def fake_run_analysis(stock_code, stock_name, db_path, checkpoint_path, variant, run_mode):
        call_log.append(variant)
        action_by_variant = {"single_llm": "观望", "no_debate": "买入", "full": "买入"}
        return {"status": "success", "final_decision": type("D", (), {"action": action_by_variant[variant]})()}

    monkeypatch.setattr(ablation, "run_analysis", fake_run_analysis)

    result = ablation.run_ablation_for_stock("600519", "贵州茅台", db_path="x.db", checkpoint_path="y.db", repeats=3)

    assert call_log.count("single_llm") == 3
    assert call_log.count("no_debate") == 3
    assert call_log.count("full") == 3
    assert result["full"]["actions"] == ["买入", "买入", "买入"]
    assert result["full"]["consistency"] == 1.0
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_eval/test_ablation.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 eval/ablation.py**

```python
# eval/ablation.py
from app.pipeline import run_analysis
from eval.metrics import consistency_rate

VARIANT_REGISTRY = {
    "single_llm": "单LLM直接决策",
    "no_debate": "四份背景报告直接给投资经理，跳过辩论与风控复核",
    "full": "完整流程（四报告 + 辩论 + 经理 + 风控复核）",
}


def run_ablation_for_stock(stock_code: str, stock_name: str, db_path: str,
                            checkpoint_path: str, repeats: int = 3) -> dict:
    results = {}
    for variant in VARIANT_REGISTRY:
        actions = []
        for _ in range(repeats):
            outcome = run_analysis(
                stock_code, stock_name, db_path=db_path, checkpoint_path=checkpoint_path,
                variant=variant, run_mode="ablation",
            )
            if outcome["status"] == "success":
                actions.append(outcome["final_decision"].action)
        results[variant] = {
            "actions": actions,
            "consistency": consistency_rate(actions),
        }
    return results
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_eval/test_ablation.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/ablation.py tests/test_eval/test_ablation.py
git commit -m "feat: extensible variant registry for ablation runs"
```

---

### Task 24: 每周批量评估

**Files:**
- Create: `eval/batch_runner.py`
- Test: `tests/test_eval/test_batch_runner.py`

**Interfaces:**
- Consumes: `eval.ablation.run_ablation_for_stock`
- Produces: `eval.batch_runner.run_weekly_batch(stock_pool: list[tuple[str, str]], db_path: str, checkpoint_path: str) -> dict`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_eval/test_batch_runner.py
import eval.batch_runner as batch_runner

def test_run_weekly_batch_covers_full_pool(monkeypatch):
    calls = []

    def fake_run_ablation(stock_code, stock_name, db_path, checkpoint_path, repeats=3):
        calls.append(stock_code)
        return {"full": {"actions": ["买入"] * 3, "consistency": 1.0}}

    monkeypatch.setattr(batch_runner, "run_ablation_for_stock", fake_run_ablation)

    pool = [("600519", "贵州茅台"), ("000001", "平安银行")]
    summary = batch_runner.run_weekly_batch(pool, db_path="x.db", checkpoint_path="y.db")

    assert set(calls) == {"600519", "000001"}
    assert set(summary.keys()) == {"600519", "000001"}
    assert summary["600519"]["full"]["consistency"] == 1.0
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_eval/test_batch_runner.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 eval/batch_runner.py**

```python
# eval/batch_runner.py
from eval.ablation import run_ablation_for_stock


def run_weekly_batch(stock_pool: list[tuple[str, str]], db_path: str, checkpoint_path: str) -> dict:
    summary = {}
    for stock_code, stock_name in stock_pool:
        summary[stock_code] = run_ablation_for_stock(
            stock_code, stock_name, db_path=db_path, checkpoint_path=checkpoint_path,
        )
    return summary
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_eval/test_batch_runner.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/batch_runner.py tests/test_eval/test_batch_runner.py
git commit -m "feat: weekly stock-pool batch evaluation runner"
```

---

### Task 25: Streamlit 前端（分析页 / 历史页 / 评估看板）

**Files:**
- Create: `ui/streamlit_app.py`

**Interfaces:**
- Consumes: `app.pipeline.run_analysis`, `app.db.get_conn`, `eval.metrics.*`, `app.config.DB_PATH`, `app.config.CHECKPOINT_PATH`

此任务是 UI 层，Streamlit 应用不适合用 pytest 做自动化断言（设计文档 §13 明确把真实集成/交互放在自动化测试范围之外），验收方式为手动运行 + 目测。

- [ ] **Step 1: 实现 ui/streamlit_app.py**

```python
# ui/streamlit_app.py
import streamlit as st

from app.config import DB_PATH, CHECKPOINT_PATH
from app.pipeline import run_analysis
from app.db import get_conn
from eval.metrics import hit_rate, brier_score, calibration_buckets

DISCLAIMER = "本系统仅用于学习与研究，输出不构成任何投资建议，不提供实盘交易指令。"

st.set_page_config(page_title="多Agent股票辩论分析系统", layout="wide")
page = st.sidebar.radio("页面", ["分析", "历史记录", "评估看板"])

if page == "分析":
    st.title("个股多Agent辩论分析")
    stock_code = st.text_input("股票代码", placeholder="如 600519")
    stock_name = st.text_input("股票名称（可选）", "")
    if st.button("开始分析") and stock_code:
        with st.spinner("分析中..."):
            result = run_analysis(stock_code, stock_name, db_path=DB_PATH, checkpoint_path=CHECKPOINT_PATH)
        if result["status"] == "failed":
            st.error(f"分析失败：{result.get('error')}")
        else:
            final = result["final_decision"]
            st.success(f"最终决策：{final.action}（信心度 {final.confidence:.2f}）")
            st.write(final.reasoning)

elif page == "历史记录":
    st.title("历史分析记录")
    stock_filter = st.text_input("按股票代码筛选（留空显示全部）", "")
    with get_conn(DB_PATH) as conn:
        if stock_filter:
            rows = conn.execute(
                "SELECT * FROM analysis_runs WHERE stock_code = ? ORDER BY created_at DESC LIMIT 50",
                (stock_filter,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM analysis_runs ORDER BY created_at DESC LIMIT 50"
            ).fetchall()
    for row in rows:
        st.write(f"[{row['created_at']}] {row['stock_code']} {row['stock_name']} → "
                  f"{row['final_action']} (conf={row['confidence']}, status={row['status']})")

else:
    st.title("评估看板")
    with get_conn(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT o.action AS action, o.confidence AS confidence, "
            "o.alpha_t5 AS alpha_t5, o.alpha_t20 AS alpha_t20 "
            "FROM decision_outcomes o WHERE o.backfilled_at IS NOT NULL"
        ).fetchall()
    rows = [dict(r) for r in rows]
    st.metric("T+20 命中率", hit_rate(rows, "t20") or "样本不足")
    st.metric("T+20 Brier Score", brier_score(rows, "t20") or "样本不足")
    st.write("置信度校准分桶：", calibration_buckets(rows, "t20"))

st.sidebar.markdown("---")
st.sidebar.caption(DISCLAIMER)
st.markdown("---")
st.caption(DISCLAIMER)
```

- [ ] **Step 2: 手动运行验证**

Run: `streamlit run ui/streamlit_app.py`
验证清单：
1. 「分析」页输入一个真实股票代码（如 `600519`），点击"开始分析"，确认能看到最终决策或明确的失败信息（需要在 `.env` 中配置好至少一个 provider 的 API key）。
2. 「历史记录」页能看到刚才那条记录，按股票代码筛选功能正常。
3. 「评估看板」页在样本不足时显示"样本不足"而不是报错。
4. 页脚和侧边栏都显示免责声明文案。

- [ ] **Step 3: Commit**

```bash
git add ui/streamlit_app.py
git commit -m "feat: Streamlit UI with analysis, history, and eval dashboard pages"
```

---

### Task 26: README 与合规声明收尾

**Files:**
- Create: `README.md`

**Interfaces:**
- 无代码接口，纯文档任务。

- [ ] **Step 1: 写 README.md**

```markdown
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
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README with setup instructions and compliance disclaimer"
```

---

## Self-Review

**1. Spec coverage：**
- §1.1 数字归代码/叙述归LLM → Task 5（indicators.py）+ 各 Agent prompt 显式声明 + Task 21（provenance.py）校验。
- §1.2 禁止假装回测 → Task 22（backfill.py 只做前向回填，无历史日期回测入口）。
- §1.3 失败显式化 → Task 6（akshare_client 抛 DataFetchError）+ Task 19（pipeline.py failed 分支）。
- §1.4 消融证明架构价值 → Task 23/24（ablation.py / batch_runner.py）。
- §3/§4 架构与节点 → Task 7-18。
- §5 记忆注入 → Task 14/15。
- §6 数据流 → Task 19（pipeline.py）。
- §7 数据库设计 → Task 4。
- §8 LLMFactory 按节点配置 → Task 3。
- §9 结构化输出+Checkpointer → 各 Agent 任务的 Pydantic schema + Task 18（SqliteSaver）。
- §10 错误处理 → Task 6/19（数据失败）+ moderator 6轮兜底（Task 13）。
- §11 评估体系 → Task 20-24。
- §12 目录结构 → File Structure 章节已对齐。
- §13 测试计划 → 每个 Task 都含对应测试文件。
- §14 合规声明 → Task 25（UI 页脚）+ Task 26（README）。

**2. Placeholder scan：** 已检查全部任务，未发现 TBD/TODO 或占位断言（Task 21 曾有一处占位断言，自查时已直接改为真实断言）。

**3. Type consistency：** `run(state: dict) -> dict` 签名在全部 Agent 任务中保持一致；`get_llm(node_name)` 的 node_name 字符串（`"fundamental"`, `"risk"`, `"technical"`, `"sentiment"`, `"bull"`, `"bear"`, `"moderator"`, `"manager"`, `"risk_review"`, `"single_llm"`）与 Task 3 `NODE_TIERS` 的 key 一一对应；`compile_graph(variant, checkpoint_path)` 签名在 Task 18/19 中一致；`run_analysis(..., checkpoint_path, variant, run_mode)` 签名在 Task 19/23/24 中一致。
