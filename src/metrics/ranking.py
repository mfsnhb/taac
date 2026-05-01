from __future__ import annotations

from math import log2


def recall_at_k(predictions: list[int], target: int, k: int) -> float:
    topk = predictions[:k]
    return 1.0 if target in topk else 0.0


def hit_rate_at_k(predictions: list[int], target: int, k: int) -> float:
    return recall_at_k(predictions, target, k)


def ndcg_at_k(predictions: list[int], target: int, k: int) -> float:
    topk = predictions[:k]
    for index, item_id in enumerate(topk):
        if item_id == target:
            return 1.0 / log2(index + 2)
    return 0.0


def mean_metric(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
