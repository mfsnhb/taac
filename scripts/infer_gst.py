from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from _bootstrap import bootstrap

bootstrap()

from src.baseline.evaluator import evaluate_topk_predictions
from src.generative.decoder import SidDecoder
from src.generative.evaluation import infer_results
from src.generative.script_utils import (
    build_generative_model,
    load_sid_runtime,
    resolve_generative_lengths,
    resolve_item_feature_lookup_from_config,
    resolve_user_feature_store_from_config,
)
from src.utils.config import load_yaml
from src.utils.io import dump_json, load_json
from src.utils.logging import setup_logging


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _config_bool(config: dict[str, object], key: str, default: bool) -> bool:
    value = config.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _resolve_dense_rerank_mode(config: dict[str, object]) -> str:
    if not _config_bool(config, "dense_rerank", True):
        return "none"
    mode = str(config.get("dense_rerank_mode", "dense")).strip().lower()
    if mode in {"off", "false", "none", "no"}:
        return "none"
    if mode not in {"dense", "hybrid"}:
        raise ValueError(f"Unsupported dense_rerank_mode={mode!r}.")
    return mode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-path", nargs="+", required=True)
    parser.add_argument("--target-path", required=True)
    parser.add_argument("--item-sid-path", required=True)
    parser.add_argument("--sid-to-items-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--item-feat-path")
    parser.add_argument("--indexer-path")
    parser.add_argument("--mm81-emb-path")
    parser.add_argument("--mm82-emb-path")
    parser.add_argument("--user-feat-path")
    parser.add_argument(
        "--config",
        default=Path(__file__).resolve().parents[1] / "configs" / "generative" / "sid_generator_gst.yaml",
    )
    parser.add_argument("--predictions-path", required=True)
    parser.add_argument("--eval-report-path", required=True)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--scanner-batch-size", type=int)
    parser.add_argument("--log-every-steps", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--item-feature-cache-dir", default="data/processed/cache/item_features")
    parser.add_argument("--item-feature-cache-dtype", default="float16")
    parser.add_argument("--item-hotness-cache-path", default="data/processed/generative/item_hotness.pt")
    parser.add_argument("--item-hotness-bucket-count", type=int, default=32)
    parser.add_argument("--item-hotness-dim", type=int, default=32)
    parser.add_argument("--include-beam-items", action="store_true")
    parser.add_argument("--include-candidate-scores", action="store_true")
    args = parser.parse_args()

    config_path = _resolve_path(args.config)
    seq_paths = [_resolve_path(path) for path in args.seq_path]
    target_path = _resolve_path(args.target_path)
    item_sid_path = _resolve_path(args.item_sid_path)
    sid_to_items_path = _resolve_path(args.sid_to_items_path)
    checkpoint_path = _resolve_path(args.checkpoint)
    predictions_path = _resolve_path(args.predictions_path)
    eval_report_path = _resolve_path(args.eval_report_path)
    item_feat_arg_path = _resolve_path(args.item_feat_path) if args.item_feat_path else None
    indexer_arg_path = _resolve_path(args.indexer_path) if args.indexer_path else None
    mm81_emb_arg_path = _resolve_path(args.mm81_emb_path) if args.mm81_emb_path else None
    mm82_emb_arg_path = _resolve_path(args.mm82_emb_path) if args.mm82_emb_path else None
    user_feat_arg_path = _resolve_path(args.user_feat_path) if args.user_feat_path else None
    item_feature_cache_dir = _resolve_path(args.item_feature_cache_dir) if args.item_feature_cache_dir else None

    setup_logging()
    logger = logging.getLogger(__name__)
    config = load_yaml(config_path)
    config["item_hotness_dim"] = int(args.item_hotness_dim)
    architecture = str(config.get("architecture", "gst")).strip().lower()
    dense_rerank_mode = _resolve_dense_rerank_mode(config)
    dense_rerank_alpha = float(config.get("dense_rerank_alpha", 1.0))
    eval_batch_size = int(config["batch_size"])
    scanner_batch_size = int(args.scanner_batch_size) if args.scanner_batch_size is not None else eval_batch_size
    action_vocab_size = int(config.get("action_vocab_size", 8))

    sid_runtime = load_sid_runtime(item_sid_path, action_vocab_size=action_vocab_size)
    item_to_sid = sid_runtime.item_to_sid
    unknown_sid = sid_runtime.unknown_sid
    sid_vocab_sizes = sid_runtime.sid_vocab_sizes
    max_len, model_max_seq_len = resolve_generative_lengths(
        architecture=architecture,
        config=config,
    )
    sid_to_items = load_json(sid_to_items_path)
    user_feature_store, user_feat_path = resolve_user_feature_store_from_config(
        config=config,
        user_feat_arg_path=user_feat_arg_path,
        scanner_batch_size=scanner_batch_size,
    )
    logger.info(
        "User feature store loaded: path=%s sparse=%d array=%d array_len=%d",
        user_feat_path,
        user_feature_store.sparse_feature_count,
        user_feature_store.array_feature_count,
        user_feature_store.array_max_len,
    )
    logger.info(
        "Semantic ID coverage: item_sid_rows=%d unknown_sid=%s unknown_sid_item_count=%d",
        len(item_to_sid),
        list(unknown_sid) if unknown_sid is not None else None,
        int(sid_runtime.unknown_sid_item_count),
    )

    item_feature_lookup, item_feat_path, indexer_path = resolve_item_feature_lookup_from_config(
        config=config,
        item_feat_arg_path=item_feat_arg_path,
        indexer_arg_path=indexer_arg_path,
        mm81_emb_arg_path=mm81_emb_arg_path,
        mm82_emb_arg_path=mm82_emb_arg_path,
        item_ids=list(item_to_sid.keys()),
        scanner_batch_size=scanner_batch_size,
        cache_dir=item_feature_cache_dir,
        cache_dtype=str(args.item_feature_cache_dtype),
        item_hotness_seq_paths=seq_paths,
        item_hotness_enabled=True,
        item_hotness_cache_path=args.item_hotness_cache_path,
        item_hotness_bucket_count=int(args.item_hotness_bucket_count),
        item_hotness=None,
        logger=logger,
    )
    if item_feature_lookup is not None:
        logger.info(
            "Item feature lookup loaded: item_feat_path=%s indexer_path=%s items=%d features=%s hotness=%s",
            item_feat_path,
            indexer_path,
            int(item_feature_lookup.item_ids.numel()),
            list(item_feature_lookup.feature_ids),
            list(item_feature_lookup.hotness_ids),
        )
        logger.info(
            "Item dense feature lookup loaded: mm81_dim=%d mm82_dim=%d",
            int(item_feature_lookup.mm81_dim),
            int(item_feature_lookup.mm82_dim),
        )

    model = build_generative_model(
        architecture=architecture,
        config=config,
        sid_vocab_sizes=sid_vocab_sizes,
        action_vocab_size=action_vocab_size,
        max_seq_len=model_max_seq_len,
        user_feature_store=user_feature_store,
        item_feature_lookup=item_feature_lookup,
    ).to(config["device"])
    state_dict = torch.load(checkpoint_path, map_location=torch.device(config["device"]))
    model.load_state_dict(state_dict)
    model.eval()
    logger.info(
        "GST inference model loaded: checkpoint=%s device=%s seq_paths=%s target=%s predictions=%s eval_report=%s",
        checkpoint_path,
        config["device"],
        [str(path) for path in seq_paths],
        target_path,
        predictions_path,
        eval_report_path,
    )

    decoder = SidDecoder(
        sid_to_items=sid_to_items,
        fallback_items=[int(item_id) for item_id in sorted(item_to_sid) if int(item_id) != 0],
    )
    results = infer_results(
        model=model,
        seq_paths=seq_paths,
        target_seq_path=target_path,
        item_to_sid=item_to_sid,
        decoder=decoder,
        user_feature_store=user_feature_store,
        item_feature_lookup=item_feature_lookup,
        max_len=max_len,
        batch_size=eval_batch_size,
        scanner_batch_size=scanner_batch_size,
        time_gap_bucket_count=int(config.get("time_gap_bucket_count", 64)),
        timestamp_bucket_count=int(config.get("timestamp_bucket_count", 8192)),
        device=config["device"],
        top_k=int(args.top_k),
        beam_size=max(1, int(args.beam_size)),
        dense_rerank_mode=dense_rerank_mode,
        dense_rerank_alpha=dense_rerank_alpha,
        num_workers=int(args.num_workers),
        log_every_steps=int(args.log_every_steps),
        include_beam_items=bool(args.include_beam_items),
        include_candidate_scores=bool(args.include_candidate_scores),
        logger=logger,
    )
    top_k_values = [10, 20, 30]
    if int(args.top_k) not in top_k_values:
        top_k_values.append(int(args.top_k))
    top_k_values = [top_k for top_k in sorted(set(top_k_values)) if top_k <= int(args.top_k)]
    predictions = [[int(item_id) for item_id in result["predictions"]] for result in results]
    targets = [int(result["target_item_id"]) for result in results]
    metrics = {}
    for top_k in top_k_values:
        metric = evaluate_topk_predictions(predictions=predictions, targets=targets, k=top_k)
        metrics[f"k_{top_k}"] = {
            "top_k": int(top_k),
            "recall": float(metric.recall_at_10),
            "ndcg": float(metric.ndcg_at_10),
            "hit_rate": float(metric.hit_rate_at_10),
            "sample_count": int(metric.sample_count),
        }
    report = {
        "seq_paths": [str(path) for path in seq_paths],
        "target_path": str(target_path),
        "prediction_count": int(len(results)),
        "top_k": int(args.top_k),
        "beam_size": int(args.beam_size),
        "dense_rerank_mode": dense_rerank_mode,
        "dense_rerank_alpha": float(dense_rerank_alpha),
        "include_beam_items": bool(args.include_beam_items),
        "include_candidate_scores": bool(args.include_candidate_scores),
        "metrics": metrics,
    }
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    eval_report_path.parent.mkdir(parents=True, exist_ok=True)
    dump_json(predictions_path, results)
    dump_json(eval_report_path, report)
    logger.info(
        "GST inference completed: predictions=%s eval_report=%s samples=%d",
        predictions_path,
        eval_report_path,
        len(results),
    )


if __name__ == "__main__":
    main()
