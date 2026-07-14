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
