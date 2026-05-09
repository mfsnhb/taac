from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from _bootstrap import bootstrap

bootstrap()

from src.generative.dataset import (
    GSTLastClickEvalDataset,
    EncoderDecoderEvalDataset,
    identity_collate,
)
from src.generative.decoder import SidDecoder
from src.generative.inference import (
    predict_topk_items_gst,
    predict_topk_items_encoder_decoder,
)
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
    parser.add_argument("--seq-path", required=True)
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
        default=Path(__file__).resolve().parents[1] / "configs" / "generative" / "sid_generator_encoder_decoder.yaml",
    )
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--scanner-batch-size", type=int)
    parser.add_argument("--click-action", type=int, default=1)
    parser.add_argument("--log-every-steps", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    config_path = _resolve_path(args.config)
    item_sid_path = _resolve_path(args.item_sid_path)
    sid_to_items_path = _resolve_path(args.sid_to_items_path)
    checkpoint_path = _resolve_path(args.checkpoint)
    output_path = _resolve_path(args.output_path)
    seq_path = _resolve_path(args.seq_path)
    item_feat_arg_path = _resolve_path(args.item_feat_path) if args.item_feat_path else None
    indexer_arg_path = _resolve_path(args.indexer_path) if args.indexer_path else None
    mm81_emb_arg_path = _resolve_path(args.mm81_emb_path) if args.mm81_emb_path else None
    mm82_emb_arg_path = _resolve_path(args.mm82_emb_path) if args.mm82_emb_path else None
    user_feat_arg_path = _resolve_path(args.user_feat_path) if args.user_feat_path else None

    setup_logging()
    logger = logging.getLogger(__name__)
    config = load_yaml(config_path)
    architecture = str(config.get("architecture", "encoder_decoder")).strip().lower()
    dense_rerank_mode = _resolve_dense_rerank_mode(config)
    dense_rerank_alpha = float(config.get("dense_rerank_alpha", 1.0))

    eval_batch_size = int(config["batch_size"])
    scanner_batch_size = int(args.scanner_batch_size) if args.scanner_batch_size is not None else eval_batch_size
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
        int(unknown_sid_item_count),
    )
    logger.info(
        "SID layout: inferred_sid_codebook_sizes=%s sid_vocab_sizes=%s",
        [int(size) - 1 for size in sid_vocab_sizes],
        [int(size) for size in sid_vocab_sizes],
    )

    fallback_items = [int(item_id) for item_id, _ in sorted(item_to_sid.items(), key=lambda kv: kv[0]) if int(item_id) != 0]
    decoder = SidDecoder(
        sid_to_items=sid_to_items,
        fallback_items=fallback_items,
    )
    item_feature_lookup = None

    if architecture == "encoder_decoder":
        dataset = EncoderDecoderEvalDataset(
            seq_path=seq_path,
            item_to_sid=item_to_sid,
            token_layout=token_layout,
            user_feature_store=user_feature_store,
            max_len=max_len,
            max_seq_len=model_max_seq_len,
            batch_size=eval_batch_size,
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
                "Encoder-decoder inference from seq parquet: seq_path=%s batch_size=%d top_k=%d beam_size=%d "
                "click_action=%d num_workers=%d max_len=%d model_max_seq_len=%d"
            ),
            seq_path,
            eval_batch_size,
            int(args.top_k),
            int(args.beam_size),
            int(args.click_action),
            int(args.num_workers),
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
        dataset = GSTLastClickEvalDataset(
            seq_path=str(seq_path),
            item_to_sid=item_to_sid,
            user_feature_store=user_feature_store,
            max_len=max_len,
            batch_size=eval_batch_size,
            scanner_batch_size=scanner_batch_size,
            click_action=int(args.click_action),
            time_gap_bucket_count=int(config.get("time_gap_bucket_count", 64)),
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
                "Inference from raw seq: seq_path=%s batch_size=%d top_k=%d beam_size=%d "
                "dense_rerank_mode=%s dense_rerank_alpha=%.4f click_action=%d num_workers=%d "
                "max_len=%d model_max_seq_len=%d"
            ),
            seq_path,
            eval_batch_size,
            int(args.top_k),
            int(args.beam_size),
            dense_rerank_mode,
            float(dense_rerank_alpha),
            int(args.click_action),
            int(args.num_workers),
            int(max_len),
            int(model_max_seq_len),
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
        "Inference model loaded: checkpoint=%s architecture=%s device=%s output=%s",
        checkpoint_path,
        architecture,
        config["device"],
        output_path,
    )

    output_predictions: list[dict[str, object]] = []
    step = 0
    total_samples = 0
    started_at = time.monotonic()

    for batch in loader:
        step += 1
        if step == 1:
            logger.info("Inference first batch received: keys=%s", sorted(batch.keys()))
        if architecture == "encoder_decoder":
            model_batch = {
                "encoder_tokens": batch["encoder_tokens"].to(config["device"]),
                "encoder_mask": batch["encoder_mask"].to(config["device"]),
                "user_id": batch["user_id"].to(config["device"]),
                "user_sparse": batch["user_sparse"].to(config["device"]),
                "user_array": batch["user_array"].to(config["device"]),
                "user_array_mask": batch["user_array_mask"].to(config["device"]),
            }
        else:
            model_batch = {
                "event_item_ids": batch["event_item_ids"].to(config["device"]),
                "event_action_ids": batch["event_action_ids"].to(config["device"]),
                "event_time_gap_ids": batch["event_time_gap_ids"].to(config["device"]),
                "token_type_ids": batch["token_type_ids"].to(config["device"]),
                "event_mask": batch["event_mask"].to(config["device"]),
                "user_id": batch["user_id"].to(config["device"]),
                "user_sparse": batch["user_sparse"].to(config["device"]),
                "user_array": batch["user_array"].to(config["device"]),
                "user_array_mask": batch["user_array_mask"].to(config["device"]),
            }
        if architecture == "encoder_decoder":
            predictions, _ = predict_topk_items_encoder_decoder(
                model=model,
                batch=model_batch,
                decoder=decoder,
                top_k=int(args.top_k),
                beam_size=max(1, int(args.beam_size)),
                click_action=int(args.click_action),
            )
        else:
            predictions, _ = predict_topk_items_gst(
                model=model,
                batch=model_batch,
                decoder=decoder,
                item_feature_lookup=item_feature_lookup,
                top_k=int(args.top_k),
                beam_size=max(1, int(args.beam_size)),
                rerank=bool(dense_rerank_mode != "none"),
                rerank_mode=dense_rerank_mode,
                hybrid_dense_weight=float(dense_rerank_alpha),
            )

        batch_size = len(predictions)
        total_samples += batch_size
        for user_id, target_item_id, items in zip(
            batch["user_id"].detach().cpu().tolist(),
            batch["target_item_id"].detach().cpu().tolist(),
            predictions,
        ):
            output_predictions.append(
                {
                    "user_id": int(user_id),
                    "target_item_id": int(target_item_id),
                    "predictions": [int(item_id) for item_id in items],
                }
            )

        if step == 1 or step % max(1, int(args.log_every_steps)) == 0:
            elapsed = time.monotonic() - started_at
            throughput = total_samples / max(elapsed, 1e-6)
            logger.info(
                "Infer step %d samples=%d batch_size=%d throughput=%.2f samples/s elapsed=%.1fs",
                step,
                total_samples,
                batch_size,
                throughput,
                elapsed,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dump_json(output_path, output_predictions)
    elapsed = time.monotonic() - started_at
    throughput = total_samples / max(elapsed, 1e-6)
    logger.info(
        "Inference completed: samples=%d steps=%d throughput=%.2f samples/s elapsed=%.1fs output=%s",
        total_samples,
        step,
        throughput,
        elapsed,
        output_path,
    )


if __name__ == "__main__":
    main()
