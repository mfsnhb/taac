from __future__ import annotations

import argparse
import logging
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from _bootstrap import bootstrap

bootstrap()

from src.generative.dataset import TrainDataset, build_item_logq, identity_collate
from src.generative.decoder import SidDecoder
from src.generative.evaluation import infer_results
from src.baseline.evaluator import evaluate_topk_predictions
from src.generative.script_utils import (
    build_generative_model,
    load_matching_state_dict_by_shape,
    load_item_hotness_cache,
    load_sid_runtime,
    load_logq_cache,
    resolve_generative_lengths,
    resolve_item_feature_lookup_from_config,
    resolve_item_hotness_cache_path,
    resolve_logq_cache_path,
    resolve_user_feature_store_from_config,
    save_item_hotness_cache,
    save_logq_cache,
)
from src.generative.trainer import train_one_epoch
from src.utils.config import load_yaml
from src.utils.io import dump_json, load_json
from src.utils.logging import setup_logging
from src.utils.seed import set_seed


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _parse_hard_negative_schedule(value: object) -> tuple[tuple[int, int], ...]:
    if not value:
        return ()
    schedule: list[tuple[int, int]] = []
    for item in value:
        if isinstance(item, dict):
            start_step = int(item["start_step"])
            topk = int(item["topk"])
        else:
            start_step = int(item[0])
            topk = int(item[1])
        if topk > 0:
            schedule.append((start_step, topk))
    return tuple(sorted(schedule, key=lambda item: int(item[0])))



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-path", required=True)
    parser.add_argument("--valid-target-path")
    parser.add_argument("--item-sid-path", required=True)
    parser.add_argument("--sid-to-items-path")
    parser.add_argument("--item-feat-path")
    parser.add_argument("--indexer-path")
    parser.add_argument("--mm81-emb-path")
    parser.add_argument("--mm82-emb-path")
    parser.add_argument("--user-feat-path")
    parser.add_argument(
        "--config",
        default=Path(__file__).resolve().parents[1] / "configs" / "generative" / "sid_generator_gst.yaml",
    )
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--item-tower-init-checkpoint")
    parser.add_argument("--scanner-batch-size", type=int)
    parser.add_argument("--click-action", type=int, default=1)
    parser.add_argument("--log-every-steps", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--item-feature-cache-dir", default="data/processed/cache/item_features")
    parser.add_argument("--item-feature-cache-dtype", default="float16")
    parser.add_argument("--item-hotness-cache-path", default="data/processed/generative/item_hotness.pt")
    parser.add_argument("--item-hotness-bucket-count", type=int, default=32)
    parser.add_argument("--item-hotness-dim", type=int, default=32)
    parser.add_argument("--early-stop-patience", type=int)
    parser.add_argument("--early-stop-min-delta", type=float)
    parser.add_argument("--early-stop-min-epochs", type=int)
    parser.add_argument("--eval-log-every-batches", type=int, default=200)
    parser.add_argument("--early-stop-rerank-mode", choices=["none", "dense", "hybrid"], default="hybrid")
    args = parser.parse_args()

    config_path = _resolve_path(args.config)
    seq_path = _resolve_path(args.seq_path)
    valid_target_path = _resolve_path(args.valid_target_path) if args.valid_target_path else None
    item_sid_path = _resolve_path(args.item_sid_path)
    sid_to_items_path = _resolve_path(args.sid_to_items_path) if args.sid_to_items_path else item_sid_path.with_name(
        item_sid_path.name.replace("item_sid_", "sid_to_items_").replace(".parquet", ".json")
    )
    item_feat_arg_path = _resolve_path(args.item_feat_path) if args.item_feat_path else None
    indexer_arg_path = _resolve_path(args.indexer_path) if args.indexer_path else None
    mm81_emb_arg_path = _resolve_path(args.mm81_emb_path) if args.mm81_emb_path else None
    mm82_emb_arg_path = _resolve_path(args.mm82_emb_path) if args.mm82_emb_path else None
    output_path = _resolve_path(args.output_path)
    resume_checkpoint_path = _resolve_path(args.resume_checkpoint) if args.resume_checkpoint else None
    item_tower_init_checkpoint_path = _resolve_path(args.item_tower_init_checkpoint) if args.item_tower_init_checkpoint else None
    user_feat_arg_path = _resolve_path(args.user_feat_path) if args.user_feat_path else None
    item_feature_cache_dir = _resolve_path(args.item_feature_cache_dir) if args.item_feature_cache_dir else None

    setup_logging()
    logger = logging.getLogger(__name__)
    config = load_yaml(config_path)
    config["item_hotness_dim"] = int(args.item_hotness_dim)
    set_seed(42)

    architecture = str(config.get("architecture", "gst")).strip().lower()
    action_vocab_size = int(config.get("action_vocab_size", 8))
    sid_runtime = load_sid_runtime(item_sid_path, action_vocab_size=action_vocab_size)
    sid_to_items = load_json(sid_to_items_path)
    item_to_sid = sid_runtime.item_to_sid
    unknown_sid = sid_runtime.unknown_sid
    unknown_sid_item_count = sid_runtime.unknown_sid_item_count
    sid_vocab_sizes = sid_runtime.sid_vocab_sizes
    max_len, token_seq_len = resolve_generative_lengths(
        architecture=architecture,
        config=config,
    )

    train_batch_size = int(config["batch_size"])
    scanner_batch_size = int(args.scanner_batch_size) if args.scanner_batch_size is not None else train_batch_size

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
        int(unknown_sid_item_count),
    )
    logger.info(
        "SID layout: inferred_sid_codebook_sizes=%s sid_vocab_sizes=%s",
        [int(size) - 1 for size in sid_vocab_sizes],
        [int(size) for size in sid_vocab_sizes],
    )

    early_stop_patience = (
        int(args.early_stop_patience)
        if args.early_stop_patience is not None
        else int(config.get("early_stop_patience", 0))
    )
    early_stop_min_delta = (
        float(args.early_stop_min_delta)
        if args.early_stop_min_delta is not None
        else float(config.get("early_stop_min_delta", 0.0))
    )
    early_stop_min_epochs = (
        int(args.early_stop_min_epochs)
        if args.early_stop_min_epochs is not None
        else int(config.get("early_stop_min_epochs", 1))
    )
    early_stop_patience = max(0, early_stop_patience)
    early_stop_min_delta = max(0.0, early_stop_min_delta)
    early_stop_min_epochs = max(1, early_stop_min_epochs)
    eval_top_k = int(config.get("eval_top_k", 10))
    eval_beam_size = int(config.get("eval_beam_size", 20))
    eval_max_samples = int(config.get("eval_max_samples", 5000))

    logq = None
    item_hotness = None
    sampling_power = float(config.get("sampling_power", 0.75))
    resolved_logq_cache_path = resolve_logq_cache_path(config.get("logq_cache_path"))
    resolved_hotness_cache_path = resolve_item_hotness_cache_path(config.get("logq_cache_path"))
    if bool(config.get("logq_debias", True)):
        if resolved_logq_cache_path is not None and resolved_logq_cache_path.exists():
            try:
                logq = load_logq_cache(resolved_logq_cache_path, sampling_power=sampling_power)
                logger.info("GST LogQ cache loaded: path=%s", resolved_logq_cache_path)
            except ValueError as exc:
                logger.info("GST LogQ cache rebuild required: path=%s reason=%s", resolved_logq_cache_path, exc)
        if resolved_hotness_cache_path is not None and resolved_hotness_cache_path.exists():
            try:
                item_hotness = load_item_hotness_cache(resolved_hotness_cache_path)
                logger.info("GST item hotness cache loaded: path=%s", resolved_hotness_cache_path)
            except ValueError as exc:
                logger.info("GST item hotness cache rebuild required: path=%s reason=%s", resolved_hotness_cache_path, exc)
        if logq is None or item_hotness is None:
            logq_build = build_item_logq(
                seq_path=str(seq_path),
                max_len=max_len,
                scanner_batch_size=scanner_batch_size,
                sampling_power=sampling_power,
                hotness_bucket_count=int(args.item_hotness_bucket_count),
            )
            logq = logq_build.logq
            item_hotness = logq_build.item_hotness
            if resolved_logq_cache_path is not None:
                save_logq_cache(
                    resolved_logq_cache_path,
                    logq,
                    seq_path=seq_path,
                    max_len=max_len,
                    item_sid_path=item_sid_path,
                )
                logger.info("GST LogQ cache saved: path=%s", resolved_logq_cache_path)
            if resolved_hotness_cache_path is not None:
                save_item_hotness_cache(
                    resolved_hotness_cache_path,
                    item_hotness,
                    seq_path=seq_path,
                    max_len=max_len,
                    hotness_bucket_count=int(args.item_hotness_bucket_count),
                    item_sid_path=item_sid_path,
                )
                logger.info("GST item hotness cache saved: path=%s", resolved_hotness_cache_path)
        logger.info(
            "GST LogQ debias enabled: unique_items=%d supervised_positions=%d min_logq=%.6f sampling_power=%.4f sampling_items=%d",
            logq.unique_item_count,
            logq.supervised_position_count,
            logq.min_logq,
            logq.sampling_power,
            int(logq.sampling_item_ids.numel()),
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
        item_hotness_seq_paths=(seq_path,),
        item_hotness_enabled=True,
        item_hotness_cache_path=args.item_hotness_cache_path,
        item_hotness_bucket_count=int(args.item_hotness_bucket_count),
        item_hotness=item_hotness,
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
    dataset = TrainDataset(
        seq_path=str(seq_path),
        item_to_sid=item_to_sid,
        user_feature_store=user_feature_store,
        max_len=max_len,
        batch_size=train_batch_size,
        scanner_batch_size=scanner_batch_size,
        click_action=int(args.click_action),
        time_gap_bucket_count=int(config.get("time_gap_bucket_count", 64)),
        timestamp_bucket_count=int(config.get("timestamp_bucket_count", 8192)),
        item_logq=None if logq is None else logq.item_logq,
        min_logq=None if logq is None else logq.min_logq,
        negative_sampling_item_ids=None if logq is None else logq.sampling_item_ids,
        negative_sampling_probs=None if logq is None else logq.sampling_probs,
        exposure_negative_loss_weight=float(config.get("exposure_negative_loss_weight", 0.2)),
        infonce_num_negatives=int(config.get("infonce_num_negatives", 0)),
    )
    loader = DataLoader(
        dataset,
        batch_size=None,
        collate_fn=identity_collate,
        num_workers=int(args.num_workers),
        persistent_workers=bool(args.num_workers > 0),
        pin_memory=bool(str(config["device"]).startswith("cuda")),
    )
    logger.info(
        (
            "Training from raw seq: seq_path=%s scanner_batch_size=%d train_batch_size=%d "
            "num_workers=%d click_action=%d architecture=%s max_len=%d sid_levels=%d"
        ),
        seq_path,
        scanner_batch_size,
        train_batch_size,
        int(args.num_workers),
        int(args.click_action),
        architecture,
        int(max_len),
        len(sid_vocab_sizes),
    )

    model = build_generative_model(
        architecture=architecture,
        config=config,
        sid_vocab_sizes=sid_vocab_sizes,
        action_vocab_size=action_vocab_size,
        max_seq_len=token_seq_len,
        user_feature_store=user_feature_store,
        item_feature_lookup=item_feature_lookup,
    ).to(config["device"])
    total_params = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable_params = sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
    logger.info(
        "Model initialized: architecture=%s total_params=%d trainable_params=%d",
        architecture,
        total_params,
        trainable_params,
    )
    if resume_checkpoint_path is not None:
        state_dict = torch.load(resume_checkpoint_path, map_location=str(config["device"]))
        model.load_state_dict(state_dict)
        logger.info("Model weights loaded from checkpoint: path=%s", resume_checkpoint_path)
    elif item_tower_init_checkpoint_path is not None:
        load_matching_state_dict_by_shape(
            model=model.item_tower,
            checkpoint_path=item_tower_init_checkpoint_path,
            device=config["device"],
            logger=logger,
        )
        logger.info("Item tower warm-started from tokenizer checkpoint: path=%s", item_tower_init_checkpoint_path)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]), weight_decay=1e-5)

    def _snapshot_state_dict() -> dict[str, torch.Tensor]:
        return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    def _evaluate_ndcg10() -> float:
        if valid_target_path is None:
            return float("nan")
        decoder = SidDecoder(
            sid_to_items=sid_to_items,
            fallback_items=[int(item_id) for item_id in sorted(item_to_sid) if int(item_id) != 0],
        )
        results = infer_results(
            model=model,
            seq_paths=[seq_path],
            target_seq_path=valid_target_path,
            item_to_sid=item_to_sid,
            decoder=decoder,
            user_feature_store=user_feature_store,
            item_feature_lookup=item_feature_lookup,
            max_len=max_len,
            batch_size=train_batch_size,
            scanner_batch_size=scanner_batch_size,
            time_gap_bucket_count=int(config.get("time_gap_bucket_count", 64)),
            timestamp_bucket_count=int(config.get("timestamp_bucket_count", 8192)),
            device=config["device"],
            top_k=eval_top_k,
            beam_size=eval_beam_size,
            dense_rerank_mode=str(args.early_stop_rerank_mode),
            dense_rerank_alpha=float(config.get("dense_rerank_alpha", 0.2)),
            num_workers=0,
            log_every_steps=int(args.eval_log_every_batches),
            max_samples=eval_max_samples,
            logger=logger,
        )
        predictions = [[int(item_id) for item_id in result["predictions"]] for result in results]
        targets = [int(result["target_item_id"]) for result in results]
        report = evaluate_topk_predictions(predictions=predictions, targets=targets, k=eval_top_k)
        return float(report.ndcg_at_10)

    total_epochs = int(config["epochs"])
    hard_negative_schedule = _parse_hard_negative_schedule(config.get("hard_negative_schedule", ()))
    logger.info("GST hard negative schedule: %s", list(hard_negative_schedule))
    global_step = 0
    best_loss = float("inf")
    best_ndcg10 = float("-inf")
    best_epoch = 0
    best_state_dict = None
    best_report = None
    last_report = None
    no_improve_epochs = 0
    epochs_ran = 0
    stopped_early = False

    for epoch_idx in range(total_epochs):
        last_report = train_one_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            device=str(config["device"]),
            item_feature_lookup=item_feature_lookup,
            sid_loss_weight=float(config.get("sid_loss_weight", 1.0)),
            infonce_loss_weight=float(config.get("infonce_loss_weight", 1.0)),
            sid_level_loss_weights=tuple(float(value) for value in config.get("sid_level_loss_weights", [1.0, 0.5])),
            infonce_temperature=float(config.get("infonce_temperature", 0.1)),
            hard_negative_schedule=hard_negative_schedule,
            initial_global_step=int(global_step),
            epoch_index=epoch_idx + 1,
            total_epochs=total_epochs,
            log_every_steps=int(args.log_every_steps),
            logger=logger,
        )
        global_step += max(0, int(last_report.steps))
        epochs_ran = epoch_idx + 1
        epoch_checkpoint_path = output_path.with_name(f"{output_path.stem}.epoch{epochs_ran:03d}{output_path.suffix}")
        epoch_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), epoch_checkpoint_path)
        logger.info("Epoch checkpoint saved: path=%s", epoch_checkpoint_path)

        eval_ndcg10 = _evaluate_ndcg10()
        improved = eval_ndcg10 > best_ndcg10 + early_stop_min_delta
        if improved:
            best_loss = last_report.loss
            best_ndcg10 = eval_ndcg10
            best_epoch = epochs_ran
            best_state_dict = _snapshot_state_dict()
            best_report = last_report
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        level_loss_log = " ".join(
            f"sid{level_idx + 1}_loss={float(level_loss):.6f}"
            for level_idx, level_loss in enumerate(last_report.sid_level_losses)
        )
        level_hit_log = " ".join(
            f"sid{level_idx + 1}_hit10={float(level_hit):.6f}"
            for level_idx, level_hit in enumerate(last_report.sid_level_hit10)
        )
        logger.info(
            (
                "Epoch %d/%d loss=%.6f sid_loss=%.6f infonce=%.6f "
                "supervised_positions=%d val_ndcg10=%.6f %s %s"
            ),
            epoch_idx + 1,
            total_epochs,
            last_report.loss,
            last_report.sid_loss,
            last_report.infonce_loss,
            int(last_report.supervised_positions),
            eval_ndcg10,
            level_loss_log,
            level_hit_log,
        )

        if (
            early_stop_patience > 0
            and epochs_ran >= early_stop_min_epochs
            and no_improve_epochs >= early_stop_patience
        ):
            stopped_early = True
            logger.info(
                "Early stopping at epoch %d/%d: best_ndcg10=%.6f best_loss=%.6f epoch=%d",
                epochs_ran,
                total_epochs,
                best_ndcg10,
                best_loss,
                best_epoch,
            )
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    selected_report = best_report or last_report

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    metrics_path = output_path.with_suffix(".metrics.json")
    if selected_report is not None:
        metrics = asdict(selected_report)
        metrics["best_epoch"] = int(best_epoch or epochs_ran)
        metrics["best_loss"] = float(best_loss if best_epoch > 0 else selected_report.loss)
        metrics["best_val_ndcg10"] = float(best_ndcg10)
        metrics["eval_top_k"] = int(eval_top_k)
        metrics["eval_beam_size"] = int(eval_beam_size)
        metrics["eval_max_samples"] = int(eval_max_samples)
        metrics["valid_target_path"] = None if valid_target_path is None else str(valid_target_path)
        metrics["early_stop_rerank_mode"] = str(args.early_stop_rerank_mode)
        metrics["epochs_ran"] = int(epochs_ran)
        metrics["stopped_early"] = bool(stopped_early)
        metrics["early_stop_patience"] = int(early_stop_patience)
        metrics["early_stop_min_delta"] = float(early_stop_min_delta)
        metrics["early_stop_min_epochs"] = int(early_stop_min_epochs)
        metrics["architecture"] = str(architecture)
        metrics["total_params"] = int(total_params)
        metrics["trainable_params"] = int(trainable_params)
        metrics["sid_vocab_sizes"] = [int(size) for size in sid_vocab_sizes]
        metrics["inferred_sid_codebook_sizes"] = [int(size) - 1 for size in sid_vocab_sizes]
        metrics["max_len"] = int(max_len)
        metrics["gradient_checkpointing"] = bool(config.get("gradient_checkpointing", False))
        metrics["item_embedding_dim"] = int(getattr(model, "item_embedding_dim", 0))
        metrics["use_item_tower"] = bool(config.get("use_item_tower", False))
        metrics["item_tower_item_hash_size"] = int(config.get("item_tower_item_hash_size", 1_000_003))
        metrics["item_tower_item_id_dim"] = int(config.get("item_tower_item_id_dim", 0))
        metrics["item_tower_sparse_base_dim"] = int(config.get("item_tower_sparse_base_dim", 0))
        metrics["item_feat_path"] = item_feat_path
        metrics["indexer_path"] = indexer_path
        metrics["item_feature_ids"] = None if item_feature_lookup is None else list(item_feature_lookup.feature_ids)
        metrics["sid_loss_weight"] = float(config.get("sid_loss_weight", 1.0))
        metrics["infonce_loss_weight"] = float(config.get("infonce_loss_weight", 1.0))
        metrics["infonce_temperature"] = float(config.get("infonce_temperature", 0.1))
        metrics["infonce_num_negatives"] = int(config.get("infonce_num_negatives", 0))
        metrics["sampling_power"] = float(config.get("sampling_power", 0.75))
        metrics["exposure_negative_loss_weight"] = float(config.get("exposure_negative_loss_weight", 0.2))
        metrics["logq_debias"] = bool(config.get("logq_debias", True))
        metrics["logq_cache_path"] = None if resolved_logq_cache_path is None else str(resolved_logq_cache_path)
        metrics["item_hotness_cache_path"] = None if resolved_hotness_cache_path is None else str(resolved_hotness_cache_path)
        metrics["logq_unique_item_count"] = None if logq is None else int(logq.unique_item_count)
        metrics["logq_supervised_position_count"] = None if logq is None else int(logq.supervised_position_count)
        metrics["logq_min"] = None if logq is None else float(logq.min_logq)
        metrics["unknown_sid"] = list(unknown_sid) if unknown_sid is not None else None
        metrics["unknown_sid_item_count"] = int(unknown_sid_item_count)
        metrics["training_objective"] = "next_item_hierarchical_sid_and_infonce"
        metrics["seq_path"] = str(seq_path)
        dump_json(metrics_path, metrics)
        logger.info("Training completed: checkpoint=%s metrics=%s", output_path, metrics_path)
    else:
        logger.info("Training completed: checkpoint=%s", output_path)


if __name__ == "__main__":
    main()
