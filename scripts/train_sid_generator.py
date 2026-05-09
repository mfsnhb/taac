from __future__ import annotations

import argparse
import logging
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from _bootstrap import bootstrap

bootstrap()

from src.generative.dataset import (
    GSTTrainDataset,
    EncoderDecoderTrainDataset,
    build_next_item_target_logq,
    identity_collate,
)
from src.generative.script_utils import (
    build_generative_model,
    load_sid_runtime,
    load_target_logq_cache,
    resolve_generative_lengths,
    resolve_item_feature_lookup_from_config,
    resolve_logq_cache_path,
    resolve_user_feature_store_from_config,
    save_target_logq_cache,
)
from src.generative.trainer import train_one_epoch, train_one_epoch_gst
from src.utils.config import load_yaml
from src.utils.io import dump_json
from src.utils.logging import setup_logging
from src.utils.seed import set_seed


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-path", required=True)
    parser.add_argument("--item-sid-path", required=True)
    parser.add_argument("--item-feat-path")
    parser.add_argument("--indexer-path")
    parser.add_argument("--mm81-emb-path")
    parser.add_argument("--mm82-emb-path")
    parser.add_argument("--user-feat-path")
    parser.add_argument(
        "--config",
        default=Path(__file__).resolve().parents[1] / "configs" / "generative" / "sid_generator_encoder_decoder.yaml",
    )
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--scanner-batch-size", type=int)
    parser.add_argument("--click-action", type=int, default=1)
    parser.add_argument("--log-every-steps", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--early-stop-patience", type=int)
    parser.add_argument("--early-stop-min-delta", type=float)
    parser.add_argument("--early-stop-min-epochs", type=int)
    args = parser.parse_args()

    config_path = _resolve_path(args.config)
    seq_path = _resolve_path(args.seq_path)
    item_sid_path = _resolve_path(args.item_sid_path)
    item_feat_arg_path = _resolve_path(args.item_feat_path) if args.item_feat_path else None
    indexer_arg_path = _resolve_path(args.indexer_path) if args.indexer_path else None
    mm81_emb_arg_path = _resolve_path(args.mm81_emb_path) if args.mm81_emb_path else None
    mm82_emb_arg_path = _resolve_path(args.mm82_emb_path) if args.mm82_emb_path else None
    output_path = _resolve_path(args.output_path)
    resume_checkpoint_path = _resolve_path(args.resume_checkpoint) if args.resume_checkpoint else None
    user_feat_arg_path = _resolve_path(args.user_feat_path) if args.user_feat_path else None

    setup_logging()
    logger = logging.getLogger(__name__)
    config = load_yaml(config_path)
    set_seed(42)

    architecture = str(config.get("architecture", "encoder_decoder")).strip().lower()
    action_vocab_size = int(config.get("action_vocab_size", 8))
    sid_runtime = load_sid_runtime(item_sid_path, action_vocab_size=action_vocab_size)
    item_to_sid = sid_runtime.item_to_sid
    unknown_sid = sid_runtime.unknown_sid
    unknown_sid_item_count = sid_runtime.unknown_sid_item_count
    sid_vocab_sizes = sid_runtime.sid_vocab_sizes
    token_layout = sid_runtime.token_layout
    max_len, model_max_seq_len = resolve_generative_lengths(
        architecture=architecture,
        token_layout=token_layout,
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

    item_feature_lookup = None
    item_feat_path = None
    indexer_path = None
    if architecture == "encoder_decoder":
        dataset = EncoderDecoderTrainDataset(
            seq_path=str(seq_path),
            item_to_sid=item_to_sid,
            token_layout=token_layout,
            user_feature_store=user_feature_store,
            max_len=max_len,
            max_seq_len=model_max_seq_len,
            batch_size=train_batch_size,
            scanner_batch_size=scanner_batch_size,
            click_action=int(args.click_action),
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
                "Training from streaming seq parquet: seq_path=%s scanner_batch_size=%d train_batch_size=%d "
                "num_workers=%d click_action=%d architecture=%s max_len=%d model_max_seq_len=%d"
            ),
            seq_path,
            scanner_batch_size,
            train_batch_size,
            int(args.num_workers),
            int(args.click_action),
            architecture,
            int(max_len),
            int(model_max_seq_len),
        )
    else:
        item_feature_lookup, item_feat_path, indexer_path = resolve_item_feature_lookup_from_config(
            config=config,
            item_feat_arg_path=item_feat_arg_path,
            indexer_arg_path=indexer_arg_path,
            mm81_emb_arg_path=mm81_emb_arg_path,
            mm82_emb_arg_path=mm82_emb_arg_path,
            item_ids=list(item_to_sid.keys()),
            scanner_batch_size=scanner_batch_size,
        )
        if item_feature_lookup is not None:
            logger.info(
                "Item feature lookup loaded: item_feat_path=%s indexer_path=%s items=%d features=%s",
                item_feat_path,
                indexer_path,
                int(item_feature_lookup.item_ids.numel()),
                list(item_feature_lookup.feature_ids),
            )
            logger.info(
                "Item dense feature lookup loaded: mm81_dim=%d mm82_dim=%d",
                int(item_feature_lookup.mm81_dim),
                int(item_feature_lookup.mm82_dim),
        )
        target_logq = None
        sampling_power = float(config.get("sampling_power", 0.75))
        resolved_logq_cache_path = resolve_logq_cache_path(config.get("logq_cache_path"))
        if bool(config.get("logq_debias", True)):
            if resolved_logq_cache_path is not None and resolved_logq_cache_path.exists():
                try:
                    target_logq = load_target_logq_cache(resolved_logq_cache_path, sampling_power=sampling_power)
                    logger.info("GST LogQ cache loaded: path=%s", resolved_logq_cache_path)
                except ValueError as exc:
                    logger.info("GST LogQ cache rebuild required: path=%s reason=%s", resolved_logq_cache_path, exc)
            if target_logq is None:
                target_logq = build_next_item_target_logq(
                    seq_path=str(seq_path),
                    max_len=max_len,
                    scanner_batch_size=scanner_batch_size,
                    sampling_power=sampling_power,
                )
                if resolved_logq_cache_path is not None:
                    save_target_logq_cache(
                        resolved_logq_cache_path,
                        target_logq,
                        seq_path=seq_path,
                        max_len=max_len,
                        item_sid_path=item_sid_path,
                    )
                    logger.info("GST LogQ cache saved: path=%s", resolved_logq_cache_path)
            logger.info(
                "GST LogQ debias enabled: unique_items=%d supervised_positions=%d min_logq=%.6f sampling_power=%.4f sampling_items=%d",
                target_logq.unique_item_count,
                target_logq.supervised_position_count,
                target_logq.min_logq,
                target_logq.sampling_power,
                int(target_logq.sampling_item_ids.numel()),
            )
        dataset = GSTTrainDataset(
            seq_path=str(seq_path),
            item_to_sid=item_to_sid,
            user_feature_store=user_feature_store,
            max_len=max_len,
            batch_size=train_batch_size,
            scanner_batch_size=scanner_batch_size,
            click_action=int(args.click_action),
            time_gap_bucket_count=int(config.get("time_gap_bucket_count", 64)),
            item_logq=None if target_logq is None else target_logq.item_logq,
            min_logq=None if target_logq is None else target_logq.min_logq,
            negative_sampling_item_ids=None if target_logq is None else target_logq.sampling_item_ids,
            negative_sampling_probs=None if target_logq is None else target_logq.sampling_probs,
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
                "num_workers=%d click_action=%d architecture=%s max_len=%d model_max_seq_len=%d "
                "sid_levels=%d"
            ),
            seq_path,
            scanner_batch_size,
            train_batch_size,
            int(args.num_workers),
            int(args.click_action),
            architecture,
            int(max_len),
            int(model_max_seq_len),
            len(sid_vocab_sizes),
        )

    model = build_generative_model(
        architecture=architecture,
        config=config,
        sid_vocab_sizes=sid_vocab_sizes,
        action_vocab_size=action_vocab_size,
        max_seq_len=model_max_seq_len,
        user_feature_store=user_feature_store,
        item_feature_lookup=item_feature_lookup,
        item_tower_role="retrieval",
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
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]), weight_decay=1e-5)
    exposure_negative_loss_weight = float(config.get("exposure_negative_loss_weight", 1.0))

    def _snapshot_state_dict() -> dict[str, torch.Tensor]:
        return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    total_epochs = int(config["epochs"])
    best_loss = float("inf")
    best_epoch = 0
    best_state_dict = None
    best_report = None
    last_report = None
    no_improve_epochs = 0
    epochs_ran = 0
    stopped_early = False

    for epoch_idx in range(total_epochs):
        if architecture == "encoder_decoder":
            last_report = train_one_epoch(
                model=model,
                loader=loader,
                optimizer=optimizer,
                device=str(config["device"]),
                exposure_negative_loss_weight=exposure_negative_loss_weight,
                epoch_index=epoch_idx + 1,
                total_epochs=total_epochs,
                log_every_steps=int(args.log_every_steps),
                logger=logger,
            )
        else:
            last_report = train_one_epoch_gst(
                model=model,
                loader=loader,
                optimizer=optimizer,
                device=str(config["device"]),
                item_feature_lookup=item_feature_lookup,
                sid_loss_weight=float(config.get("sid_loss_weight", 1.0)),
                infonce_loss_weight=float(config.get("infonce_loss_weight", 1.0)),
                infonce_temperature=float(config.get("infonce_temperature", 0.1)),
                epoch_index=epoch_idx + 1,
                total_epochs=total_epochs,
                log_every_steps=int(args.log_every_steps),
                logger=logger,
            )
        epochs_ran = epoch_idx + 1
        epoch_checkpoint_path = output_path.with_name(f"{output_path.stem}.epoch{epochs_ran:03d}{output_path.suffix}")
        epoch_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), epoch_checkpoint_path)
        logger.info("Epoch checkpoint saved: path=%s", epoch_checkpoint_path)

        if last_report.loss + early_stop_min_delta < best_loss:
            best_loss = last_report.loss
            best_epoch = epochs_ran
            best_state_dict = _snapshot_state_dict()
            best_report = last_report
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if architecture == "encoder_decoder":
            logger.info(
                (
                    "Epoch %d/%d loss=%.6f pos_loss=%.6f neg_loss=%.6f "
                    "masked_acc=%.6f pos_tokens=%d neg_tokens=%d"
                ),
                epoch_idx + 1,
                total_epochs,
                last_report.loss,
                last_report.positive_loss,
                last_report.negative_loss,
                last_report.masked_token_accuracy,
                int(last_report.supervised_tokens),
                int(last_report.negative_supervised_tokens),
            )
        else:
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
                    "supervised_positions=%d %s %s"
                ),
                epoch_idx + 1,
                total_epochs,
                last_report.loss,
                last_report.sid_loss,
                last_report.infonce_loss,
                int(last_report.supervised_positions),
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
                "Early stopping at epoch %d/%d: best_loss=%.6f epoch=%d",
                epochs_ran,
                total_epochs,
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
        metrics["epochs_ran"] = int(epochs_ran)
        metrics["stopped_early"] = bool(stopped_early)
        metrics["early_stop_patience"] = int(early_stop_patience)
        metrics["early_stop_min_delta"] = float(early_stop_min_delta)
        metrics["early_stop_min_epochs"] = int(early_stop_min_epochs)
        metrics["architecture"] = str(config.get("architecture", "encoder_decoder"))
        metrics["total_params"] = int(total_params)
        metrics["trainable_params"] = int(trainable_params)
        metrics["token_vocab_size"] = int(token_layout.total_vocab_size)
        metrics["sid_vocab_sizes"] = [int(size) for size in sid_vocab_sizes]
        metrics["inferred_sid_codebook_sizes"] = [int(size) - 1 for size in sid_vocab_sizes]
        metrics["max_len"] = int(max_len)
        metrics["model_max_seq_len"] = int(model_max_seq_len)
        metrics["gradient_checkpointing"] = bool(config.get("gradient_checkpointing", False))
        if architecture == "encoder_decoder":
            metrics["exposure_negative_loss_weight"] = float(exposure_negative_loss_weight)
        else:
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
            metrics["logq_unique_item_count"] = None if target_logq is None else int(target_logq.unique_item_count)
            metrics["logq_supervised_position_count"] = None if target_logq is None else int(target_logq.supervised_position_count)
            metrics["logq_min"] = None if target_logq is None else float(target_logq.min_logq)
        metrics["unknown_sid"] = list(unknown_sid) if unknown_sid is not None else None
        metrics["unknown_sid_item_count"] = int(unknown_sid_item_count)
        metrics["training_objective"] = (
            "next_click_encoder_decoder_sid_teacher_forcing"
            if architecture == "encoder_decoder"
            else "gst_hierarchical_sid_and_infonce"
        )
        metrics["seq_path"] = str(seq_path)
        dump_json(metrics_path, metrics)
        logger.info("Training completed: checkpoint=%s metrics=%s", output_path, metrics_path)
    else:
        logger.info("Training completed: checkpoint=%s", output_path)


if __name__ == "__main__":
    main()
