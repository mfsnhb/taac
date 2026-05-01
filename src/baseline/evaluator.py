from __future__ import annotations

from dataclasses import dataclass

from src.metrics.ranking import hit_rate_at_k, mean_metric, ndcg_at_k, recall_at_k


@dataclass(slots=True)
class RankingReport:
    recall_at_10: float
    ndcg_at_10: float
    hit_rate_at_10: float
    sample_count: int


def evaluate_topk_predictions(
    predictions: list[list[int]],
    targets: list[int],
    k: int = 10,
) -> RankingReport:
    recalls = [recall_at_k(prediction, target, k) for prediction, target in zip(predictions, targets)]
    ndcgs = [ndcg_at_k(prediction, target, k) for prediction, target in zip(predictions, targets)]
    hit_rates = [hit_rate_at_k(prediction, target, k) for prediction, target in zip(predictions, targets)]
    return RankingReport(
        recall_at_10=mean_metric(recalls),
        ndcg_at_10=mean_metric(ndcgs),
        hit_rate_at_10=mean_metric(hit_rates),
        sample_count=len(targets),
    )
