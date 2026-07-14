MIN_SAMPLE_SIZE = 30


def _is_hit(action: str, alpha: float) -> bool:
    if action == "买入":
        return alpha > 0
    return alpha < 0  # action == "卖出"


def _directional_rows(rows: list[dict], horizon: str) -> list[dict]:
    alpha_key = f"alpha_{horizon}"
    return [r for r in rows if r["action"] in ("买入", "卖出") and r.get(alpha_key) is not None]


def hit_rate(rows: list[dict], horizon: str) -> float | None:
    directional = _directional_rows(rows, horizon)
    if len(directional) < MIN_SAMPLE_SIZE:
        return None
    alpha_key = f"alpha_{horizon}"
    hits = sum(1 for r in directional if _is_hit(r["action"], r[alpha_key]))
    return hits / len(directional)


def brier_score(rows: list[dict], horizon: str) -> float | None:
    directional = _directional_rows(rows, horizon)
    if len(directional) < MIN_SAMPLE_SIZE:
        return None
    alpha_key = f"alpha_{horizon}"
    total = 0.0
    for r in directional:
        outcome = 1.0 if _is_hit(r["action"], r[alpha_key]) else 0.0
        total += (r["confidence"] - outcome) ** 2
    return total / len(directional)


def calibration_buckets(rows: list[dict], horizon: str, bucket_size: float = 0.1) -> dict:
    alpha_key = f"alpha_{horizon}"
    buckets: dict[str, list[int]] = {}
    for r in _directional_rows(rows, horizon):
        bucket_index = int(round(r["confidence"] / bucket_size, 6))
        bucket_start = bucket_index * bucket_size
        key = f"{bucket_start:.1f}-{bucket_start + bucket_size:.1f}"
        hit = 1 if _is_hit(r["action"], r[alpha_key]) else 0
        buckets.setdefault(key, []).append(hit)
    return {k: (sum(v) / len(v) if len(v) >= MIN_SAMPLE_SIZE else None) for k, v in buckets.items()}


def consistency_rate(action_runs: list[str]) -> float:
    if not action_runs:
        return 0.0
    majority = max(set(action_runs), key=action_runs.count)
    return action_runs.count(majority) / len(action_runs)
