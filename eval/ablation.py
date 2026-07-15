from app.pipeline import run_analysis
from eval.metrics import consistency_rate

VARIANT_REGISTRY = {
    "single_llm": "单LLM直接决策",
    "no_debate": "四份背景报告直接给投资经理，跳过辩论与风控复核",
    "full": "完整流程（四报告 + 辩论 + 经理 + 风控复核）",
}


def run_ablation_for_stock(stock_code: str, stock_name: str, db_path: str,
                            checkpoint_path: str, repeats: int = 3, run_mode: str = "ablation") -> dict:
    results = {}
    for variant in VARIANT_REGISTRY:
        actions = []
        for _ in range(repeats):
            outcome = run_analysis(
                stock_code, stock_name, db_path=db_path, checkpoint_path=checkpoint_path,
                variant=variant, run_mode=run_mode,
            )
            if outcome["status"] == "success":
                actions.append(outcome["final_decision"].action)
        results[variant] = {
            "actions": actions,
            "consistency": consistency_rate(actions),
        }
    return results
