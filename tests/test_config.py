import importlib
import os

def test_config_reads_env_overrides(monkeypatch):
    monkeypatch.setenv("TRADER_DB_PATH", "/tmp/custom.db")
    monkeypatch.setenv("TRADER_CHECKPOINT_PATH", "/tmp/custom_ckpt.db")
    import app.config as config
    importlib.reload(config)
    assert config.DB_PATH == "/tmp/custom.db"
    assert config.CHECKPOINT_PATH == "/tmp/custom_ckpt.db"
