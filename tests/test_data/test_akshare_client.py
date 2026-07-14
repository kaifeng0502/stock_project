import pandas as pd
import pytest
import app.data.akshare_client as client
from app.data.akshare_client import (
    fetch_news, fetch_financial_data, fetch_price_history, fetch_index_price_history, DataFetchError,
)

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

def test_fetch_news_raises_on_exception(monkeypatch):
    def boom(symbol):
        raise ValueError("network error")
    monkeypatch.setattr(client.ak, "stock_news_em", boom)
    with pytest.raises(DataFetchError):
        fetch_news("600519")

def test_fetch_financial_data_raises_on_exception(monkeypatch):
    def boom(symbol):
        raise ValueError("network error")
    monkeypatch.setattr(client.ak, "stock_financial_abstract", boom)
    with pytest.raises(DataFetchError):
        fetch_financial_data("600519")

def test_fetch_price_history_raises_on_empty(monkeypatch):
    monkeypatch.setattr(client.ak, "stock_zh_a_hist", lambda symbol, period, adjust: pd.DataFrame())
    with pytest.raises(DataFetchError):
        fetch_price_history("600519")


def test_fetch_index_price_history_maps_columns(monkeypatch):
    df = pd.DataFrame([
        {"日期": "2026-01-01", "收盘": 4000.0, "成交量": 900000.0},
        {"日期": "2026-01-02", "收盘": 4010.0, "成交量": 910000.0},
    ])
    monkeypatch.setattr(client.ak, "index_zh_a_hist", lambda symbol, period: df)
    result = fetch_index_price_history("000300", months=1)
    assert result[0] == {"date": "2026-01-01", "close": 4000.0, "volume": 900000.0}


def test_fetch_index_price_history_raises_on_empty(monkeypatch):
    monkeypatch.setattr(client.ak, "index_zh_a_hist", lambda symbol, period: pd.DataFrame())
    with pytest.raises(DataFetchError):
        fetch_index_price_history("000300")


def test_fetch_index_price_history_raises_on_exception(monkeypatch):
    def boom(symbol, period):
        raise ValueError("network error")
    monkeypatch.setattr(client.ak, "index_zh_a_hist", boom)
    with pytest.raises(DataFetchError):
        fetch_index_price_history("000300")
