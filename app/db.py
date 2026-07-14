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


ANALYSIS_DETAILS_COLUMNS = {
    "fundamental_report", "risk_report", "technical_report", "sentiment_report",
    "debate_history", "preliminary_decision", "risk_review",
    "reasoning", "token_cost", "latency_ms", "debate_rounds",
}

DECISION_OUTCOMES_COLUMNS = {
    "action", "confidence", "decided_at",
    "t5_return", "t20_return",
    "benchmark_t5", "benchmark_t20",
    "industry_t5", "industry_t20",
    "alpha_t5", "alpha_t20",
    "hit_t5", "hit_t20",
    "backfilled_at",
}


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
    invalid = set(fields.keys()) - ANALYSIS_DETAILS_COLUMNS
    if invalid:
        raise ValueError(f"Invalid analysis_details column(s): {sorted(invalid)}")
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
        "SELECT o.run_id AS run_id, r.stock_code AS stock_code, o.decided_at AS decided_at, "
        "o.action AS action "
        "FROM decision_outcomes o "
        "JOIN analysis_runs r ON r.id = o.run_id "
        "WHERE o.backfilled_at IS NULL "
        "AND julianday('now') - julianday(o.decided_at) >= ?",
        (older_than_days,),
    ).fetchall()


def update_outcome_backfill(conn, run_id, **fields):
    invalid = set(fields.keys()) - DECISION_OUTCOMES_COLUMNS
    if invalid:
        raise ValueError(f"Invalid decision_outcomes column(s): {sorted(invalid)}")
    columns = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(
        f"UPDATE decision_outcomes SET {columns} WHERE run_id = ?",
        (*fields.values(), run_id),
    )
