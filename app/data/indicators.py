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
    # avg_loss == 0 makes rs undefined via the formula above (division was
    # neutralized to NaN). Handle the two degenerate cases explicitly:
    # all gains -> RSI is maximal (100); no movement at all -> neutral (50).
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    result = result.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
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
