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
    """Fetch individual A-share stock price history. Do NOT use this for index
    codes (e.g. 000300 沪深300, or industry index codes) -- ak.stock_zh_a_hist
    returns an empty DataFrame for those; use fetch_index_price_history instead."""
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


def fetch_index_price_history(index_code: str, months: int = 6) -> list[dict]:
    """Fetch index price history (e.g. 沪深300 000300, or an industry index
    code from industry_index_map). ak.stock_zh_a_hist -- the individual-stock
    endpoint -- returns an EMPTY DataFrame for index codes, so index/benchmark
    history must go through ak.index_zh_a_hist instead. Verified against the
    installed akshare (1.18.64) source (akshare/index/index_zh_em.py):
    index_zh_a_hist returns the same 日期/收盘/成交量 column names as
    stock_zh_a_hist, so the output mapping mirrors fetch_price_history's."""
    try:
        df = ak.index_zh_a_hist(symbol=index_code, period="daily")
    except Exception as exc:
        raise DataFetchError(f"index price history fetch failed for {index_code}: {exc}") from exc
    if df is None or df.empty:
        raise DataFetchError(f"no index price history for {index_code}")
    df = df.tail(months * 21)
    return [
        {"date": str(row["日期"]), "close": float(row["收盘"]), "volume": float(row["成交量"])}
        for _, row in df.iterrows()
    ]
