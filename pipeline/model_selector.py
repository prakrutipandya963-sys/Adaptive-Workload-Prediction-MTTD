"""Phase 3 (Testing) — model selection: order by Score ascending, pick the best (Fig.3 steps 12-13)."""


def select_best(results: dict):
    """results: {model_name: {"score":..., "rmse":..., "mae":..., "model":...}}"""
    best_name = min(results, key=lambda k: results[k]["score"])
    return best_name, results[best_name]
