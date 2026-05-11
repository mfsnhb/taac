from __future__ import annotations

import logging
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.generative.dataset import NextItemEvalDataset, identity_collate, UserFeatureStore
from src.generative.decoder import SidDecoder
from src.generative.inference import predict_topk_items
from src.generative.item_tower import ItemFeatureLookup
from src.generative.model import GenerativeSequentialTransducer


@torch.no_grad()
def infer_results(
    *,
    model: GenerativeSequentialTransducer,
    seq_paths: list[str | Path] | tuple[str | Path, ...],
    target_seq_path: str | Path,
    item_to_sid: dict[int, tuple[int, ...]],
    decoder: SidDecoder,
    user_feature_store: UserFeatureStore,
    item_feature_lookup: ItemFeatureLookup | None,
    max_len: int,
    batch_size: int,
    scanner_batch_size: int,
    time_gap_bucket_count: int,
    timestamp_bucket_count: int = 8192,
    device: str | torch.device,
    top_k: int,
    beam_size: int,
    dense_rerank_mode: str = "none",
    dense_rerank_alpha: float = 1.0,
    num_workers: int = 0,
    log_every_steps: int = 0,
    logger: logging.Logger | None = None,
) -> list[dict[str, object]]:
    dataset = NextItemEvalDataset(
        seq_paths=list(seq_paths),
        target_seq_path=target_seq_path,
        item_to_sid=item_to_sid,
        user_feature_store=user_feature_store,
        max_len=int(max_len),
        batch_size=int(batch_size),
        scanner_batch_size=int(scanner_batch_size),
        time_gap_bucket_count=int(time_gap_bucket_count),
        timestamp_bucket_count=int(timestamp_bucket_count),
    )
    loader = DataLoader(
        dataset,
        batch_size=None,
        collate_fn=identity_collate,
        num_workers=int(num_workers),
        persistent_workers=bool(num_workers > 0),
        pin_memory=bool(str(device).startswith("cuda")),
    )

    was_training = model.training
    model.eval()
    results: list[dict[str, object]] = []
    step = 0
    total_samples = 0
    started_at = time.monotonic()
    for batch in loader:
        step += 1
        model_batch = {
            "event_item_ids": batch["event_item_ids"].to(device),
            "event_action_ids": batch["event_action_ids"].to(device),
            "event_time_gap_ids": batch["event_time_gap_ids"].to(device),
            "event_timestamp_ids": batch["event_timestamp_ids"].to(device),
            "token_type_ids": batch["token_type_ids"].to(device),
            "event_mask": batch["event_mask"].to(device),
            "user_id": batch["user_id"].to(device),
            "user_sparse": batch["user_sparse"].to(device),
            "user_array": batch["user_array"].to(device),
            "user_array_mask": batch["user_array_mask"].to(device),
        }
        predictions, _ = predict_topk_items(
            model=model,
            batch=model_batch,
            decoder=decoder,
            item_feature_lookup=item_feature_lookup,
            top_k=int(top_k),
            beam_size=max(1, int(beam_size)),
            rerank=bool(str(dense_rerank_mode) != "none"),
            rerank_mode=str(dense_rerank_mode),
            hybrid_dense_weight=float(dense_rerank_alpha),
        )
        batch_size_value = len(predictions)
        total_samples += batch_size_value
        for user_id, target_item_id, items in zip(
            batch["user_id"].detach().cpu().tolist(),
            batch["target_item_id"].detach().cpu().tolist(),
            predictions,
        ):
            results.append(
                {
                    "user_id": int(user_id),
                    "target_item_id": int(target_item_id),
                    "predictions": [int(item_id) for item_id in items],
                }
            )
        if logger is not None and (step == 1 or (int(log_every_steps) > 0 and step % int(log_every_steps) == 0)):
            elapsed = time.monotonic() - started_at
            throughput = total_samples / max(elapsed, 1e-6)
            logger.info(
                "Eval step %d samples=%d batch_size=%d throughput=%.2f samples/s elapsed=%.1fs",
                step,
                total_samples,
                batch_size_value,
                throughput,
                elapsed,
            )

    if was_training:
        model.train()
    return results
