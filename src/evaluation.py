"""Score ranked predictions against the truth, with the official matching rule."""

import polars as pl

from src.metric import TOP_K, reciprocal_rank


def evaluate(truth: dict[str, str], predictions: dict[str, list[str]]) -> dict[str, float]:
    ranks = [reciprocal_rank(smiles, predictions.get(mid, []), TOP_K) for mid, smiles in truth.items()]
    series = pl.Series(ranks)
    return {
        "molecules": len(ranks),
        "mrr": series.mean(),
        "top1": (series == 1.0).mean(),
        "hit_at_25": (series > 0).mean(),
    }


def evaluate_keys(truth_keys: dict[str, str], predicted_keys: dict[str, list[str]], k: int = TOP_K) -> dict[str, float]:
    """Same score on precomputed matching keys: much faster than parsing SMILES."""
    ranks = []
    for mid, target in truth_keys.items():
        keys = list(predicted_keys.get(mid, []))[:k]
        ranks.append(1.0 / (keys.index(target) + 1) if target in keys else 0.0)
    series = pl.Series(ranks)
    return {
        "molecules": len(ranks),
        "mrr": series.mean(),
        "top1": (series == 1.0).mean(),
        "hit_at_25": (series > 0).mean(),
    }
