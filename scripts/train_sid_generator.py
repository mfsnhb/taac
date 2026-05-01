from __future__ import annotations

import argparse
import logging
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from _bootstrap import bootstrap

bootstrap()

from src.generative.dataset import (
    DenseEventTrainDataset,
    EncoderDecoderTrainDataset,
    build_dense_event_target_logq,
    identity_collate,
)
from src.generative.script_utils import (
    build_generative_model,
    load_item_embedding_store,
    load_sid_runtime,
    resolve_generative_lengths,
    resolve_user_feature_store_from_config,
)
from src.generative.trainer import train_one_epoch, train_one_epoch_dense_event_decoder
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
    parser.add_argument("--item-embedding-path")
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
    item_embedding_arg_path = _resolve_path(args.item_embedding_path) if args.item_embedding_path else None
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
    max_behavior_len, model_max_seq_len = resolve_generative_lengths(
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

    item_embedding_store = None
    if architecture == "encoder_decoder":
        dataset = EncoderDecoderTrainDataset(
            seq_path=str(seq_path),
            item_to_sid=item_to_sid,
            token_layout=token_layout,
            user_feature_store=user_feature_store,
            max_behavior_len=max_behavior_len,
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
                "num_workers=%d click_action=%d architecture=%s max_behavior_len=%d model_max_seq_len=%d"
            ),
            seq_path,
            scanner_batch_size,
            train_batch_size,
            int(args.num_workers),
            int(args.click_action),
            architecture,
            int(max_behavior_len),
            int(model_max_seq_len),
        )
    else:
        item_embedding_path = (
            str(item_embedding_arg_path)
            if item_embedding_arg_path is not None
            else str(_resolve_path(str(config.get("item_embedding_path"))))
            if config.get("item_embedding_path")
            else None
        )
        if not item_embedding_path:
            raise ValueError("decoder_only architecture requires --item-embedding-path or config.item_embedding_path.")
        item_embedding_store = load_item_embedding_store(item_embedding_path)
        logger.info(
            "Item embedding store loaded: path=%s item_count=%d dim=%d",
            item_embedding_path,
            item_embedding_store.item_count,
            item_embedding_store.embedding_dim,
        )
        if int(config.get("infonce_num_embedding_hard_negatives", 0)) > 0:
            neighbor_cache_path = config.get("embedding_neighbor_cache_path")
            if neighbor_cache_path:
                neighbor_cache_path = _resolve_path(str(neighbor_cache_path))
            neighbor_count = int(config.get("embedding_neighbor_count", 64))
            if neighbor_cache_path and item_embedding_store.load_neighbor_cache(neighbor_cache_path):
                logger.info(
                    "Embedding neighbor cache loaded: path=%s item_count=%d neighbor_count=%d",
                    neighbor_cache_path,
                    item_embedding_store.item_count,
                    int(item_embedding_store.neighbor_item_ids.shape[1]),
                )
            else:
                logger.info(
                    "Building embedding neighbor cache: path=%s item_count=%d neighbor_count=%d batch_size=%d device=%s",
                    neighbor_cache_path,
                    item_embedding_store.item_count,
                    neighbor_count,
                    int(config.get("embedding_neighbor_build_batch_size", 1024)),
                    str(config.get("embedding_neighbor_build_device", config.get("device", "cuda"))),
                )
                item_embedding_store.build_neighbor_cache(
                    neighbor_count=neighbor_count,
                    batch_size=int(config.get("embedding_neighbor_build_batch_size", 1024)),
                    device=str(config.get("embedding_neighbor_build_device", config.get("device", "cuda"))),
                    cache_path=neighbor_cache_path,
                )
                logger.info(
                    "Embedding neighbor cache ready: path=%s item_count=%d neighbor_count=%d",
                    neighbor_cache_path,
                    item_embedding_store.item_count,
                    int(item_embedding_store.neighbor_item_ids.shape[1]),
                )
        target_logq = None
        if bool(config.get("logq_debias", True)):
            target_logq = build_dense_event_target_logq(
                seq_path=str(seq_path),
                item_to_sid=item_to_sid,
                max_behavior_len=max_behavior_len,
                click_action=int(args.click_action),
                scanner_batch_size=scanner_batch_size,
            )
            logger.info(
                "DenseEvent LogQ debias enabled: unique_items=%d supervised_positions=%d min_logq=%.6f",
                target_logq.unique_item_count,
                target_logq.supervised_position_count,
                target_logq.min_logq,
            )
        dataset = DenseEventTrainDataset(
            seq_path=str(seq_path),
            item_to_sid=item_to_sid,
            user_feature_store=user_feature_store,
            item_embedding_store=item_embedding_store,
            max_behavior_len=max_behavior_len,
            batch_size=train_batch_size,
            scanner_batch_size=scanner_batch_size,
            click_action=int(args.click_action),
            time_gap_bucket_count=int(config.get("time_gap_bucket_count", 64)),
            target_item_logq=None if target_logq is None else target_logq.item_logq,
            min_target_logq=None if target_logq is None else target_logq.min_logq,
            infonce_num_negatives=int(config.get("infonce_num_negatives", 0)),
            infonce_num_random_negatives=None if config.get("infonce_num_random_negatives") is None else int(config.get("infonce_num_random_negatives", 0)),
            infonce_num_batch_hard_negatives=int(config.get("infonce_num_batch_hard_negatives", 0)),
            infonce_num_embedding_hard_negatives=int(config.get("infonce_num_embedding_hard_negatives", 0)),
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
                "num_workers=%d click_action=%d architecture=%s max_behavior_len=%d model_max_seq_len=%d "
                "sid_levels=%d"
            ),
            seq_path,
            scanner_batch_size,
            train_batch_size,
            int(args.num_workers),
            int(args.click_action),
            architecture,
            int(max_behavior_len),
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
        item_embedding_store=item_embedding_store,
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
            if item_embedding_store is None:
                raise RuntimeError("decoder_only training requires item_embedding_store.")
            last_report = train_one_epoch_dense_event_decoder(
                model=model,
                loader=loader,
                optimizer=optimizer,
                device=str(config["device"]),
                item_embedding_store=item_embedding_store,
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
        metrics["max_behavior_len"] = int(max_behavior_len)
        metrics["model_max_seq_len"] = int(model_max_seq_len)
        metrics["gradient_checkpointing"] = bool(config.get("gradient_checkpointing", False))
        if architecture == "encoder_decoder":
            metrics["exposure_negative_loss_weight"] = float(exposure_negative_loss_weight)
        else:
            metrics["item_embedding_dim"] = int(item_embedding_store.embedding_dim) if item_embedding_store is not None else None
            metrics["sid_loss_weight"] = float(config.get("sid_loss_weight", 1.0))
            metrics["infonce_loss_weight"] = float(config.get("infonce_loss_weight", 1.0))
            metrics["infonce_temperature"] = float(config.get("infonce_temperature", 0.1))
            metrics["infonce_num_negatives"] = int(config.get("infonce_num_negatives", 0))
            metrics["infonce_num_random_negatives"] = None if config.get("infonce_num_random_negatives") is None else int(config.get("infonce_num_random_negatives", 0))
            metrics["infonce_num_batch_hard_negatives"] = int(config.get("infonce_num_batch_hard_negatives", 0))
            metrics["infonce_num_embedding_hard_negatives"] = int(config.get("infonce_num_embedding_hard_negatives", 0))
            metrics["logq_debias"] = bool(config.get("logq_debias", True))
            metrics["logq_unique_item_count"] = None if target_logq is None else int(target_logq.unique_item_count)
            metrics["logq_supervised_position_count"] = None if target_logq is None else int(target_logq.supervised_position_count)
            metrics["logq_min"] = None if target_logq is None else float(target_logq.min_logq)
        metrics["unknown_sid"] = list(unknown_sid) if unknown_sid is not None else None
        metrics["unknown_sid_item_count"] = int(unknown_sid_item_count)
        metrics["training_objective"] = (
            "next_click_encoder_decoder_sid_teacher_forcing"
            if architecture == "encoder_decoder"
            else "dense_event_decoder_only_with_hierarchical_sid_and_infonce"
        )
        metrics["seq_path"] = str(seq_path)
        dump_json(metrics_path, metrics)
        logger.info("Training completed: checkpoint=%s metrics=%s", output_path, metrics_path)
    else:
        logger.info("Training completed: checkpoint=%s", output_path)


if __name__ == "__main__":
    main()
