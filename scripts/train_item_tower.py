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

from src.generative.dataset import (  # noqa: E402
    ItemEmbeddingTrainDataset,
    build_item_logq,
    identity_collate,
)
from src.generative.script_utils import (  # noqa: E402
    build_trainable_item_tower,
    load_item_hotness_cache,
    load_matching_state_dict_by_shape,
    load_logq_cache,
    resolve_item_feature_lookup_from_config,
    resolve_item_hotness_cache_path,
    resolve_logq_cache_path,
    resolve_user_feature_store_from_config,
    save_item_hotness_cache,
    save_logq_cache,
)
from src.generative.item_tower_pretrain import ItemTowerPretrainModel  # noqa: E402
from src.generative.trainer import train_one_epoch_item_embeddings  # noqa: E402
from src.utils.config import load_yaml  # noqa: E402
from src.utils.io import dump_json  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-path", required=True)
    parser.add_argument("--item-feat-path", required=True)
    parser.add_argument("--indexer-path", required=True)
    parser.add_argument("--user-feat-path")
    parser.add_argument("--mm81-emb-path")
    parser.add_argument("--mm82-emb-path")
    parser.add_argument(
        "--config",
        default=Path(__file__).resolve().parents[1] / "configs" / "generative" / "sid_generator_gst.yaml",
    )
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--scanner-batch-size", type=int)
    parser.add_argument("--click-action", type=int, default=1)
    parser.add_argument("--log-every-steps", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--item-feature-cache-dir", default="data/processed/cache/item_features")
    parser.add_argument("--item-feature-cache-dtype", default="float16")
    parser.add_argument("--item-hotness-cache-path", default="data/processed/generative/item_hotness.pt")
    parser.add_argument("--item-hotness-bucket-count", type=int, default=32)
    parser.add_argument("--item-hotness-dim", type=int, default=32)
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)
    set_seed(42)

    config_path = _resolve_path(args.config)
    config = load_yaml(config_path)
    config["architecture"] = "decoder_only"
    config["item_hotness_dim"] = int(args.item_hotness_dim)
    device = torch.device(str(config.get("device", "cuda")))

    seq_path = _resolve_path(args.seq_path)
    item_feat_path = _resolve_path(args.item_feat_path)
    indexer_path = _resolve_path(args.indexer_path)
    user_feat_arg_path = _resolve_path(args.user_feat_path) if args.user_feat_path else None
    mm81_emb_arg_path = _resolve_path(args.mm81_emb_path) if args.mm81_emb_path else None
    mm82_emb_arg_path = _resolve_path(args.mm82_emb_path) if args.mm82_emb_path else None
    output_path = _resolve_path(args.output_path)
    resume_checkpoint_path = _resolve_path(args.resume_checkpoint) if args.resume_checkpoint else None
    item_feature_cache_dir = _resolve_path(args.item_feature_cache_dir) if args.item_feature_cache_dir else None

    batch_size = int(config.get("item_tower_pretrain_batch_size", config.get("batch_size", 512)))
    scanner_batch_size = int(args.scanner_batch_size) if args.scanner_batch_size is not None else batch_size
    max_len = max(1, int(config.get("max_len", 100)))

    user_feature_store, user_feat_path = resolve_user_feature_store_from_config(
        config=config,
        user_feat_arg_path=user_feat_arg_path,
        scanner_batch_size=scanner_batch_size,
    )
    item_hotness = None
    logq = None
    sampling_power = float(config.get("sampling_power", 0.75))
    logq_cache_path = resolve_logq_cache_path(config.get("logq_cache_path", "data/processed/generative"))
    hotness_cache_path = resolve_item_hotness_cache_path(config.get("logq_cache_path", "data/processed/generative"))
    if hotness_cache_path is not None and hotness_cache_path.exists():
        try:
            item_hotness = load_item_hotness_cache(hotness_cache_path)
            logger.info("Item pretrain hotness cache loaded: path=%s", hotness_cache_path)
        except ValueError as exc:
            logger.info("Item pretrain hotness cache rebuild required: path=%s reason=%s", hotness_cache_path, exc)
    if bool(config.get("logq_debias", True)):
        if logq_cache_path is not None and logq_cache_path.exists():
            try:
                logq = load_logq_cache(logq_cache_path, sampling_power=sampling_power)
                logger.info("Item pretrain LogQ cache loaded: path=%s", logq_cache_path)
            except ValueError as exc:
                logger.info("Item pretrain LogQ cache rebuild required: path=%s reason=%s", logq_cache_path, exc)
    if logq is None or item_hotness is None:
        started_at = time.monotonic()
        logq_build = build_item_logq(
            seq_path=seq_path,
            max_len=max_len,
            scanner_batch_size=scanner_batch_size,
            sampling_power=sampling_power,
            hotness_bucket_count=int(args.item_hotness_bucket_count),
        )
        if logq is None:
            logq = logq_build.logq
            if logq_cache_path is not None:
                save_logq_cache(
                    logq_cache_path,
                    logq,
                    seq_path=seq_path,
                    max_len=max_len,
                )
                logger.info(
                    "Item pretrain LogQ cache saved: path=%s elapsed=%.2fs",
                    logq_cache_path,
                    time.monotonic() - started_at,
                )
        if item_hotness is None:
            item_hotness = logq_build.item_hotness
            if hotness_cache_path is not None:
                save_item_hotness_cache(
                    hotness_cache_path,
                    item_hotness,
                    seq_path=seq_path,
                    max_len=max_len,
                    hotness_bucket_count=int(args.item_hotness_bucket_count),
                )
                logger.info("Item pretrain hotness cache saved: path=%s", hotness_cache_path)
    if logq is not None:
        logger.info(
            "Item pretrain LogQ enabled: unique_items=%d supervised_positions=%d min_logq=%.6f sampling_power=%.4f sampling_items=%d",
            logq.unique_item_count,
            logq.supervised_position_count,
            logq.min_logq,
            logq.sampling_power,
            int(logq.sampling_item_ids.numel()),
        )

    item_feature_lookup, resolved_item_feat_path, resolved_indexer_path = resolve_item_feature_lookup_from_config(
        config=config,
        item_feat_arg_path=item_feat_path,
        indexer_arg_path=indexer_path,
        mm81_emb_arg_path=mm81_emb_arg_path,
        mm82_emb_arg_path=mm82_emb_arg_path,
        item_ids=(),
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
    if item_feature_lookup is None:
        raise RuntimeError("Item tower pretraining requires item_feature_lookup.")
    logger.info(
        "Item pretrain inputs loaded: seq=%s item_feat=%s indexer=%s user_feat=%s items=%d sparse_features=%s hotness=%s mm81_dim=%d mm82_dim=%d",
        seq_path,
        resolved_item_feat_path,
        resolved_indexer_path,
        user_feat_path,
        int(item_feature_lookup.item_ids.numel()),
        list(item_feature_lookup.feature_ids),
        list(item_feature_lookup.hotness_ids),
        int(item_feature_lookup.mm81_dim),
        int(item_feature_lookup.mm82_dim),
    )

    dataset = ItemEmbeddingTrainDataset(
        seq_path=seq_path,
        item_ids=item_feature_lookup.item_ids.detach().cpu().tolist(),
        user_feature_store=user_feature_store,
        max_len=max_len,
        batch_size=batch_size,
        scanner_batch_size=scanner_batch_size,
        click_action=int(args.click_action),
        time_gap_bucket_count=int(config.get("time_gap_bucket_count", 64)),
        timestamp_bucket_count=int(config.get("timestamp_bucket_count", 8192)),
        item_logq=None if logq is None else logq.item_logq,
        min_logq=None if logq is None else logq.min_logq,
        negative_sampling_item_ids=None if logq is None else logq.sampling_item_ids,
        negative_sampling_probs=None if logq is None else logq.sampling_probs,
        exposure_negative_loss_weight=float(config.get("exposure_negative_loss_weight", 0.2)),
        num_negatives=int(config.get("infonce_num_negatives", 4096)),
    )
    loader = DataLoader(
        dataset,
        batch_size=None,
        collate_fn=identity_collate,
        num_workers=int(args.num_workers),
        persistent_workers=bool(args.num_workers > 0),
        pin_memory=bool(device.type == "cuda"),
    )

    item_tower, _ = build_trainable_item_tower(
        config=config,
        item_feature_lookup=item_feature_lookup,
    )
    model = ItemTowerPretrainModel(item_tower=item_tower).to(device)
    if resume_checkpoint_path is not None:
        load_matching_state_dict_by_shape(
            model=model,
            checkpoint_path=resume_checkpoint_path,
            device=device,
            logger=logger,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("item_tower_pretrain_lr", config.get("lr", 5e-4))),
        weight_decay=float(config.get("weight_decay", 1e-5)),
    )
    total_epochs = int(config.get("item_tower_pretrain_epochs", config.get("epochs", 1)))
    total_params = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable_params = sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
    logger.info(
        "Item tower pretrain model initialized: total_params=%d trainable_params=%d batch_size=%d epochs=%d",
        total_params,
        trainable_params,
        batch_size,
        total_epochs,
    )

    last_report = None
    for epoch_idx in range(total_epochs):
        last_report = train_one_epoch_item_embeddings(
            model=model,
            loader=loader,
            optimizer=optimizer,
            device=str(device),
            item_feature_lookup=item_feature_lookup,
            infonce_temperature=float(config.get("infonce_temperature", 0.02)),
            epoch_index=epoch_idx + 1,
            total_epochs=total_epochs,
            log_every_steps=int(args.log_every_steps),
            logger=logger,
        )
        epoch_checkpoint_path = output_path.with_name(f"{output_path.stem}.epoch{epoch_idx + 1:03d}{output_path.suffix}")
        epoch_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), epoch_checkpoint_path)
        logger.info(
            "Epoch %d/%d item pretrain loss=%.6f supervised_positions=%d",
            epoch_idx + 1,
            total_epochs,
            last_report.loss,
            int(last_report.supervised_positions),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    metrics_path = output_path.with_suffix(".metrics.json")
    metrics = {} if last_report is None else asdict(last_report)
    metrics.update(
        {
            "script": "train_item_tower.py",
            "config": str(config_path),
            "seq_path": str(seq_path),
            "item_feat_path": str(resolved_item_feat_path),
            "indexer_path": str(resolved_indexer_path),
            "user_feat_path": user_feat_path,
            "mm81_dim": int(item_feature_lookup.mm81_dim),
            "mm82_dim": int(item_feature_lookup.mm82_dim),
            "batch_size": int(batch_size),
            "epochs": int(total_epochs),
            "max_len": int(max_len),
            "pretrain_objective": "next_item_pair_infonce",
            "infonce_temperature": float(config.get("infonce_temperature", 0.02)),
            "infonce_num_negatives": int(config.get("infonce_num_negatives", 4096)),
            "sampling_power": float(config.get("sampling_power", 0.75)),
            "exposure_negative_loss_weight": float(config.get("exposure_negative_loss_weight", 0.2)),
            "logq_cache_path": None if logq_cache_path is None else str(logq_cache_path),
            "hotness_cache_path": None if hotness_cache_path is None else str(hotness_cache_path),
            "item_hotness_cache_path": str(_resolve_path(args.item_hotness_cache_path)),
            "item_hotness_bucket_count": int(args.item_hotness_bucket_count),
            "item_hotness_ids": list(item_feature_lookup.hotness_ids),
            "item_feature_ids": list(config.get("shared_item_feature_ids", config.get("item_feature_ids", []))),
            "item_tower_use_mm82": bool(config.get("item_tower_use_mm82", False)),
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
        }
    )
    dump_json(metrics_path, metrics)
    logger.info("Item tower pretraining completed: checkpoint=%s metrics=%s", output_path, metrics_path)


if __name__ == "__main__":
    main()
