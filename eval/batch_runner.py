from eval.ablation import run_ablation_for_stock


def run_weekly_batch(stock_pool: list[tuple[str, str]], db_path: str, checkpoint_path: str) -> dict:
    summary = {}
    for stock_code, stock_name in stock_pool:
        summary[stock_code] = run_ablation_for_stock(
            stock_code, stock_name, db_path=db_path, checkpoint_path=checkpoint_path,
            run_mode="batch",
        )
    return summary
