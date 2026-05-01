from __future__ import annotations

import argparse
import logging
from dataclasses import asdict
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from src.baseline.evaluator import evaluate_topk_predictions
from src.utils.io import dump_json, load_json
from src.utils.logging import setup_logging


def _parse_top_k_values(default_top_k: int, raw_values: list[str] | None) -> list[int]:
    if not raw_values:
        return [int(default_top_k)]

    parsed: list[int] = []
    for raw in raw_values:
        for token in str(raw).split(","):
            value = token.strip()
            if not value:
                continue
            parsed.append(int(value))

    if not parsed:
        return [int(default_top_k)]
    if any(value <= 0 for value in parsed):
        raise ValueError(f"All top-k values must be > 0, got {parsed}")
    return sorted(set(parsed))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--top-k-values",
        nargs="+",
        help="Evaluate multiple K values, e.g. '--top-k-values 10 20 30' or '--top-k-values 10,20,30'",
    )
    args = parser.parse_args()
    predictions_path = Path(args.predictions).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()

    setup_logging()
    logger = logging.getLogger(__name__)
    rows = load_json(predictions_path)
    predictions = [[int(item_id) for item_id in row["predictions"]] for row in rows]
    targets = [int(row["target_item_id"]) for row in rows]
    top_k_values = _parse_top_k_values(default_top_k=int(args.top_k), raw_values=args.top_k_values)

    max_prediction_len = max((len(prediction) for prediction in predictions), default=0)
    max_requested_k = max(top_k_values)
    if max_requested_k > max_prediction_len:
        raise ValueError(
            f"Requested max top-k={max_requested_k}, but prediction length is only {max_prediction_len}. "
            "Re-run inference with --top-k >= requested max K."
        )

    if len(top_k_values) == 1:
        report = evaluate_topk_predictions(
            predictions=predictions,
            targets=targets,
            k=top_k_values[0],
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dump_json(output_path, asdict(report))
        logger.info("Offline eval completed: predictions=%s output=%s top_k=%d", predictions_path, output_path, top_k_values[0])
        return

    multi_reports: dict[str, dict[str, float | int]] = {}
    for k in top_k_values:
        report = evaluate_topk_predictions(
            predictions=predictions,
            targets=targets,
            k=k,
        )
        multi_reports[f"k_{k}"] = {
            "top_k": int(k),
            "recall": float(report.recall_at_10),
            "ndcg": float(report.ndcg_at_10),
            "hit_rate": float(report.hit_rate_at_10),
            "sample_count": int(report.sample_count),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dump_json(
        output_path,
        {
            "top_k_values": top_k_values,
            "reports": multi_reports,
        },
    )
    logger.info("Offline eval completed: predictions=%s output=%s top_k_values=%s", predictions_path, output_path, top_k_values)


if __name__ == "__main__":
    main()
