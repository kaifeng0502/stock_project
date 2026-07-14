# ui/streamlit_app.py
import streamlit as st

from app.config import DB_PATH, CHECKPOINT_PATH
from app.pipeline import run_analysis
from app.db import get_conn
from eval.backfill import backfill_due_outcomes
from eval.metrics import hit_rate, brier_score, calibration_buckets

DISCLAIMER = "本系统仅用于学习与研究，输出不构成任何投资建议，不提供实盘交易指令。"

st.set_page_config(page_title="多Agent股票辩论分析系统", layout="wide")

# Lazy startup trigger for T+N outcome backfill (see design doc §6/§11.1).
# Streamlit reruns this whole script on every user interaction, so guard with
# session_state to only attempt this once per browser session, not once per rerun.
if not st.session_state.get("_startup_backfill_attempted"):
    st.session_state["_startup_backfill_attempted"] = True
    try:
        backfill_due_outcomes(DB_PATH, industry_index_map={})
    except Exception as exc:
        st.sidebar.warning(f"回填任务本次未成功: {exc}")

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

    # Bug fix: use explicit is not None check to avoid treating 0.0 as falsy
    hit_rate_value = hit_rate(rows, "t20")
    hit_rate_display = hit_rate_value if hit_rate_value is not None else "样本不足"
    st.metric("T+20 命中率", hit_rate_display)

    brier_score_value = brier_score(rows, "t20")
    brier_score_display = brier_score_value if brier_score_value is not None else "样本不足"
    st.metric("T+20 Brier Score", brier_score_display)

    # Bug fix: replace None values in calibration buckets with "样本不足" string
    buckets = calibration_buckets(rows, "t20")
    buckets_display = {k: (v if v is not None else "样本不足") for k, v in buckets.items()}
    st.write("置信度校准分桶：", buckets_display)

st.sidebar.markdown("---")
st.sidebar.caption(DISCLAIMER)
st.markdown("---")
st.caption(DISCLAIMER)
