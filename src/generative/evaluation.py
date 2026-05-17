from __future__ import annotations

import logging
import random
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from src.generative.dataset import NextItemEvalDataset, identity_collate, UserFeatureStore
from src.generative.decoder import SidDecoder
from src.generative.inference import predict_topk_items
from src.generative.item_tower import ItemFeatureLookup
from src.generative.model import GenerativeSequentialTransducer


def _sample_target_seq_path(
    *,
    target_seq_path: str | Path,
    max_samples: int | None,
    scanner_batch_size: int,
    logger: logging.Logger | None = None,
) -> tuple[Path, tempfile.TemporaryDirectory[str] | None, int | None]:
    if max_samples is None:
        return Path(target_seq_path), None, None
    sample_limit = max(1, int(max_samples))
    rng = random.Random(42)
    sampled_rows: list[dict[str, object]] = []
    seen_rows = 0
    dataset = ds.dataset(str(target_seq_path), format="parquet")
    scanner = dataset.scanner(columns=["user_id", "seq"], batch_size=int(scanner_batch_size))
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            user_id = row.get("user_id")
            seq = row.get("seq")
            if user_id is None or not seq:
                continue
            seen_rows += 1
            if len(sampled_rows) < sample_limit:
                sampled_rows.append(row)
            else:
                replace_idx = rng.randrange(seen_rows)
                if replace_idx < sample_limit:
                    sampled_rows[replace_idx] = row
    if len(sampled_rows) == 0:
        return Path(target_seq_path), None, 0
    temp_dir = tempfile.TemporaryDirectory(prefix="gst_eval_targets_")
    sampled_path = Path(temp_dir.name) / "target_sample.parquet"
    pq.write_table(pa.Table.from_pylist(sampled_rows), sampled_path, compression="snappy")
    if logger is not None:
        logger.info(
            "Eval target sample written: path=%s sampled=%d scanned=%d",
            sampled_path,
            len(sampled_rows),
            seen_rows,
        )
    return sampled_path, temp_dir, len(sampled_rows)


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
    max_samples: int | None = None,
    include_beam_items: bool = False,
    include_candidate_scores: bool = False,
    logger: logging.Logger | None = None,
) -> list[dict[str, object]]:
    sampled_target_seq_path, sampled_target_dir, sampled_target_count = _sample_target_seq_path(
        target_seq_path=target_seq_path,
        max_samples=max_samples,
        scanner_batch_size=scanner_batch_size,
        logger=logger,
    )
    dataset = NextItemEvalDataset(
        seq_paths=list(seq_paths),
        target_seq_path=sampled_target_seq_path,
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
    try:
        for batch in loader:
            step += 1
            model_batch = {
                "event_item_ids": batch["event_item_ids"].to(device),
                "event_action_ids": batch["event_action_ids"].to(device),
                "event_time_gap_ids": batch["event_time_gap_ids"].to(device),
                "event_timestamp_ids": batch["event_timestamp_ids"].to(device),
                "event_weekday_ids": batch["event_weekday_ids"].to(device),
                "event_timestamp_seconds": batch["event_timestamp_seconds"].to(device),
                "token_type_ids": batch["token_type_ids"].to(device),
                "event_mask": batch["event_mask"].to(device),
                "user_id": batch["user_id"].to(device),
                "user_sparse": batch["user_sparse"].to(device),
                "user_array": batch["user_array"].to(device),
                "user_array_mask": batch["user_array_mask"].to(device),
            }
            prediction_output = predict_topk_items(
                model=model,
                batch=model_batch,
                decoder=decoder,
                item_feature_lookup=item_feature_lookup,
                top_k=int(top_k),
                beam_size=max(1, int(beam_size)),
                rerank=bool(str(dense_rerank_mode) != "none"),
                rerank_mode=str(dense_rerank_mode),
                hybrid_dense_weight=float(dense_rerank_alpha),
                return_beam_items=bool(include_beam_items),
                return_candidate_scores=bool(include_candidate_scores),
            )
            if include_candidate_scores:
                predictions, _, candidate_items, candidate_sid_scores, candidate_dense_scores = prediction_output
                beam_items = [[] for _ in predictions]
            elif include_beam_items:
                predictions, _, beam_items = prediction_output
                candidate_items = [[] for _ in predictions]
                candidate_sid_scores = [[] for _ in predictions]
                candidate_dense_scores = [[] for _ in predictions]
            else:
                predictions, _ = prediction_output
                beam_items = [[] for _ in predictions]
                candidate_items = [[] for _ in predictions]
                candidate_sid_scores = [[] for _ in predictions]
                candidate_dense_scores = [[] for _ in predictions]
            batch_size_value = len(predictions)
            total_samples += batch_size_value
            for user_id, target_item_id, items, beam_item_ids, candidate_item_ids, sid_scores, dense_scores in zip(
                batch["user_id"].detach().cpu().tolist(),
                batch["target_item_id"].detach().cpu().tolist(),
                predictions,
                beam_items,
                candidate_items,
                candidate_sid_scores,
                candidate_dense_scores,
            ):
                result = {
                    "user_id": int(user_id),
                    "target_item_id": int(target_item_id),
                    "predictions": [int(item_id) for item_id in items],
                }
                if include_beam_items:
                    result["beam_search_items"] = [int(item_id) for item_id in beam_item_ids]
                if include_candidate_scores:
                    result["candidate_items"] = [int(item_id) for item_id in candidate_item_ids]
                    result["candidate_sid_scores"] = [float(score) for score in sid_scores]
                    result["candidate_dense_scores"] = [float(score) for score in dense_scores]
                results.append(result)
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
    finally:
        if sampled_target_dir is not None:
            sampled_target_dir.cleanup()

    if was_training:
        model.train()
    return results
