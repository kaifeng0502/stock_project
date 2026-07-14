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


class _FakeConn:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class _FakeCheckpointer:
    def __init__(self):
        self.deleted_threads = []

    def delete_thread(self, thread_id):
        self.deleted_threads.append(thread_id)


def _patch_data_fetch(monkeypatch):
    monkeypatch.setattr(pipeline, "fetch_news", lambda code: [{"title": "n"}])
    monkeypatch.setattr(pipeline, "fetch_financial_data", lambda code: {"pe": 20})
    monkeypatch.setattr(pipeline, "fetch_price_history", lambda code: [{"close": 10.0, "volume": 100.0}] * 30)
    monkeypatch.setattr(pipeline, "build_past_decisions", lambda code, db_path, limit=5: None)


def test_run_analysis_marks_failed_on_graph_invoke_exception(monkeypatch, tmp_path):
    """Fix 2: any exception raised by app.invoke(...) (LLM/graph failure) must
    not escape run_analysis uncaught -- it must be recorded as a failed
    analysis_runs row, per the "失败显式化" design principle."""
    db_path = str(tmp_path / "test.db")
    ckpt_path = str(tmp_path / "ckpt.db")
    _patch_data_fetch(monkeypatch)

    class FakeApp:
        def invoke(self, state, config):
            raise RuntimeError("llm exploded")

    monkeypatch.setattr(pipeline, "compile_graph", lambda variant, checkpoint_path: FakeApp())

    result = pipeline.run_analysis("600519", "贵州茅台", db_path=db_path, checkpoint_path=ckpt_path)

    assert result["status"] == "failed"
    assert "llm exploded" in result["error"]
    with get_conn(db_path) as conn:
        run_row = conn.execute("SELECT * FROM analysis_runs WHERE id = ?", (result["run_id"],)).fetchone()
        assert run_row["status"] == "failed"
        details_row = conn.execute("SELECT * FROM analysis_details WHERE run_id = ?", (result["run_id"],)).fetchone()
        assert details_row is None


def test_run_analysis_closes_checkpoint_connection_on_invoke_failure(monkeypatch, tmp_path):
    """Fix 4: the checkpoint sqlite connection must be closed even when
    app.invoke(...) raises, to avoid leaking file descriptors."""
    db_path = str(tmp_path / "test.db")
    ckpt_path = str(tmp_path / "ckpt.db")
    _patch_data_fetch(monkeypatch)

    fake_conn = _FakeConn()

    class FakeApp:
        _checkpoint_conn = fake_conn

        def invoke(self, state, config):
            raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "compile_graph", lambda variant, checkpoint_path: FakeApp())

    pipeline.run_analysis("600519", "贵州茅台", db_path=db_path, checkpoint_path=ckpt_path)

    assert fake_conn.closed is True


def test_run_analysis_closes_and_cleans_checkpoint_on_success(monkeypatch, tmp_path):
    """Fix 4: on a successful run, the checkpoint connection must be closed and
    (per design doc §9 "运行成功完成后清理该次 checkpoint") the checkpointer's
    delete_thread must be invoked for this run's thread_id before closing."""
    db_path = str(tmp_path / "test.db")
    ckpt_path = str(tmp_path / "ckpt.db")
    _patch_data_fetch(monkeypatch)

    final = FinalDecision(action="买入", confidence=0.8, reasoning="r")
    fake_conn = _FakeConn()
    fake_checkpointer = _FakeCheckpointer()

    class FakeApp:
        _checkpoint_conn = fake_conn
        checkpointer = fake_checkpointer

        def invoke(self, state, config):
            return {**state, "fundamental_report": "F", "risk_report": "R",
                     "technical_report": "T", "sentiment_report": "S",
                     "debate_history": [], "debate_round": 2, "final_decision": final}

    monkeypatch.setattr(pipeline, "compile_graph", lambda variant, checkpoint_path: FakeApp())

    result = pipeline.run_analysis("600519", "贵州茅台", db_path=db_path, checkpoint_path=ckpt_path)

    assert result["status"] == "success"
    assert fake_conn.closed is True
    assert len(fake_checkpointer.deleted_threads) == 1
    assert fake_checkpointer.deleted_threads[0].startswith("600519-")
