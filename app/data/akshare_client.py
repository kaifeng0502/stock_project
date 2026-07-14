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
