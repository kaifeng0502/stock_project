import datetime

from app.data.akshare_client import fetch_price_history, fetch_index_price_history, DataFetchError
from app.db import get_conn, fetch_pending_outcomes, update_outcome_backfill
from eval.metrics import is_hit

BENCHMARK_CODE = "000300"


def _return_over(price_history: list[dict], decided_at: str, days: int) -> float | None:
    decided_date = decided_at[:10]
    anchor_index = None
    for i, row in enumerate(price_history):
        if row["date"][:10] >= decided_date:
            anchor_index = i
            break
    if anchor_index is None:
        return None
    end_index = anchor_index + days
    if end_index >= len(price_history):
        return None
    start = price_history[anchor_index]["close"]
    end = price_history[end_index]["close"]
    return (end - start) / start


def backfill_due_outcomes(db_path: str, industry_index_map: dict[str, str]) -> int:
    updated = 0
    with get_conn(db_path) as conn:
        pending = fetch_pending_outcomes(conn, older_than_days=20)
        for row in pending:
            stock_code, run_id, decided_at = row["stock_code"], row["run_id"], row["decided_at"]
            try:
                stock_hist = fetch_price_history(stock_code, months=2)
                bench_hist = fetch_index_price_history(BENCHMARK_CODE, months=2)
            except DataFetchError:
                continue

            t5, t20 = _return_over(stock_hist, decided_at, 5), _return_over(stock_hist, decided_at, 20)
            b5, b20 = _return_over(bench_hist, decided_at, 5), _return_over(bench_hist, decided_at, 20)
            if t20 is None or b20 is None:
                continue

            industry_code = industry_index_map.get(stock_code)
            i5 = i20 = None
            if industry_code:
                try:
                    industry_hist = fetch_index_price_history(industry_code, months=2)
                    i5 = _return_over(industry_hist, decided_at, 5)
                    i20 = _return_over(industry_hist, decided_at, 20)
                except DataFetchError:
                    pass

            alpha_t5 = (t5 - b5) if (t5 is not None and b5 is not None) else None
            alpha_t20 = t20 - b20

            action = row["action"]
            # 观望 has no directional hit/miss (design doc §11.1: "观望"单独评估,
            # not folded into direction-based hit rate) -- store None, not 0/1.
            hit_t5 = is_hit(action, alpha_t5) if (action in ("买入", "卖出") and alpha_t5 is not None) else None
            hit_t20 = is_hit(action, alpha_t20) if action in ("买入", "卖出") else None

            update_outcome_backfill(
                conn, run_id,
                t5_return=t5, t20_return=t20, benchmark_t5=b5, benchmark_t20=b20,
                industry_t5=i5, industry_t20=i20,
                alpha_t5=alpha_t5, alpha_t20=alpha_t20,
                hit_t5=int(hit_t5) if hit_t5 is not None else None,
                hit_t20=int(hit_t20) if hit_t20 is not None else None,
                backfilled_at=datetime.datetime.utcnow().isoformat(),
            )
            updated += 1
    return updated
