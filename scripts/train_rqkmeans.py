from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from _bootstrap import bootstrap

bootstrap()

from src.semantic_id.embedding_loader import load_indexer_item_map, load_precomputed_tokenizer_embeddings, load_tokenizer_embeddings
from src.semantic_id.index import build_sid_to_items, summarize_sid_collisions
from src.semantic_id.rqkmeans import fit_rqkmeans, reassign_large_bucket_rqkmeans_codes, rqkmeans_config_from_dict
from src.semantic_id.script_utils import (
    append_unknown_sid_items,
    build_item_sid_table,
    infer_sid_level_count,
    summarize_level_usage,
    write_run_manifest,
)
from src.utils.config import load_yaml
from src.utils.io import dump_json
from src.utils.logging import setup_logging


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _resolve_project_path(project_root: Path, path: str | Path) -> Path:
    value = Path(path).expanduser()
    if value.is_absolute():
        return value.resolve()
    return (project_root / value).resolve()


def _save_codebooks(
    path: Path,
    codebooks: list[np.ndarray],
    *,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"codebook_{idx}": np.asarray(codebook, dtype=np.float32) for idx, codebook in enumerate(codebooks)}
    if extra_arrays:
        arrays.update({str(name): np.asarray(array, dtype=np.float32) for name, array in extra_arrays.items()})
    with path.open("wb") as handle:
        np.savez_compressed(handle, **arrays)


def _build_unknown_sid_tuple(codebook_size: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(int(value) for value in codebook_size)


def _validate_sid_level_count(
    *,
    sid_level_count: int,
    config_num_codebooks: int,
    codebook_count: int,
) -> None:
    if int(sid_level_count) != int(config_num_codebooks):
        raise ValueError(
            f"Assigned SID level count ({sid_level_count}) does not match config.num_codebooks ({config_num_codebooks})."
        )
    if int(sid_level_count) != int(codebook_count):
        raise ValueError(f"Assigned SID level count ({sid_level_count}) does not match fitted codebooks ({codebook_count}).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mm-emb-path", default=None, help="Path to mm_emb parquet folder.")
    parser.add_argument("--indexer-path", default=None, help="Path to indexer.pkl.")
    parser.add_argument("--embedding-path", default=None, help="Path to precomputed tokenizer input embedding parquet.")
    parser.add_argument("--embedding-source", default=None, help="Logical name for embedding_path source.")
    parser.add_argument("--mm-emb-batch-size", type=int, default=None)
    parser.add_argument("--mm-scan-log-every", type=int, default=None)
    parser.add_argument(
        "--config",
        default=Path(__file__).resolve().parents[1] / "configs" / "rqkmeans" / "rqkmeans_encoder_decoder.yaml",
    )
    parser.add_argument("--output-path", default="outputs/checkpoints/rqkmeans_ckpt.npz")
    parser.add_argument("--item-sid-path", default="data/processed/semantic_id/item_sid.parquet")
    parser.add_argument("--sid-to-items-path", default="data/processed/semantic_id/sid_to_items.json")
    parser.add_argument("--report-path", default="data/processed/semantic_id/semantic_id_report.json")
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)
    config_dict = load_yaml(args.config)
    project_root = _resolve_path(args.project_root)
    output_path = _resolve_project_path(project_root, args.output_path)
    item_sid_path = _resolve_project_path(project_root, args.item_sid_path)
    sid_to_items_path = _resolve_project_path(project_root, args.sid_to_items_path)
    report_path = _resolve_project_path(project_root, args.report_path)
    config_path = _resolve_path(args.config)
    embedding_path = _resolve_path(args.embedding_path) if args.embedding_path else None
    mm_emb_path = _resolve_path(args.mm_emb_path) if args.mm_emb_path else None
    indexer_path = _resolve_path(args.indexer_path) if args.indexer_path else None

    if embedding_path is not None:
        embedding_source = str(args.embedding_source or "precomputed_parquet")
        logger.info("Loading precomputed embeddings: embedding_path=%s source=%s", embedding_path, embedding_source)
        bundle = load_precomputed_tokenizer_embeddings(embedding_path)
    else:
        if mm_emb_path is None or indexer_path is None:
            raise ValueError("Either --embedding-path or both --mm-emb-path and --indexer-path must be provided.")
        embedding_source = "mm_emb_parquet"
        logger.info(
            "Loading embeddings from parquet: mm_emb_path=%s indexer_path=%s",
            mm_emb_path,
            indexer_path,
        )
        bundle = load_tokenizer_embeddings(
            mm_emb_path=mm_emb_path,
            indexer_path=indexer_path,
            mm_emb_batch_size=int(args.mm_emb_batch_size or config_dict.get("mm_emb_batch_size", 200000)),
            mm_scan_log_every=int(args.mm_scan_log_every or config_dict.get("mm_scan_log_every", 20)),
            l2_normalize=False,
        )

    logger.info(
        "RQ-KMeans input embeddings loaded: source=%s items=%d dim=%d",
        embedding_source,
        int(bundle.embeddings.shape[0]),
        int(bundle.embeddings.shape[1]),
    )

    config = rqkmeans_config_from_dict(config_dict=config_dict, input_dim=int(bundle.embeddings.shape[1]))
    metadata_path = output_path.with_suffix(".meta.json")
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest = {
        "script": "train_rqkmeans.py",
        "argv": sys.argv,
        "config_path": str(config_path),
        "resolved_config": config_dict,
        "paths": {
            "mm_emb_path": None if mm_emb_path is None else str(mm_emb_path),
            "indexer_path": None if indexer_path is None else str(indexer_path),
            "embedding_path": None if embedding_path is None else str(embedding_path),
            "output_path": str(output_path),
            "metadata_path": str(metadata_path),
            "manifest_path": str(manifest_path),
            "item_sid_path": str(item_sid_path),
            "sid_to_items_path": str(sid_to_items_path),
            "report_path": str(report_path),
        },
        "embedding": {
            "source": embedding_source,
            "item_count": int(bundle.embeddings.shape[0]),
            "input_dim": int(bundle.embeddings.shape[1]),
            "preprocessing": bundle.metadata,
        },
        "rqkmeans": {
            "cluster_method": str(config.cluster_method),
            "num_codebooks": int(config.num_codebooks),
            "codebook_size": list(config.codebook_size),
            "max_iter": int(config.max_iter),
            "batch_size": int(config.batch_size),
            "assignment_batch_size": int(config.assignment_batch_size),
            "init_sample_size": int(config.init_sample_size),
            "top_candidates": int(config.top_candidates),
            "balance_refine_iters": int(config.balance_refine_iters),
            "random_state": int(config.random_state),
            "device": str(config.device),
            "tol": float(config.tol),
            "large_bucket_reassign_max_bucket_size": int(config_dict.get("large_bucket_reassign_max_bucket_size", 32)),
            "large_bucket_reassign_beam_width": int(config_dict.get("large_bucket_reassign_beam_width", 128)),
            "large_bucket_reassign_batch_size": int(config_dict.get("large_bucket_reassign_batch_size", 1024)),
            "large_bucket_reassign_fallback_collision_ratio": float(config_dict.get("large_bucket_reassign_fallback_collision_ratio", 0.20)),
        },
    }
    write_run_manifest(logger=logger, path=manifest_path, manifest=manifest)

    fit_result = fit_rqkmeans(bundle.embeddings, config)
    assigned_codes = fit_result.codes
    initial_item_to_sid = {
        int(item_id): tuple(int(value) for value in sid_values)
        for item_id, sid_values in zip(bundle.item_ids, assigned_codes.tolist())
    }
    initial_collision_stats = summarize_sid_collisions(initial_item_to_sid)
    large_bucket_max_bucket_size = int(config_dict.get("large_bucket_reassign_max_bucket_size", 32))
    large_bucket_beam_width = int(config_dict.get("large_bucket_reassign_beam_width", 128))
    large_bucket_batch_size = int(config_dict.get("large_bucket_reassign_batch_size", 1024))
    large_bucket_fallback_collision_ratio = float(config_dict.get("large_bucket_reassign_fallback_collision_ratio", 0.20))
    large_bucket_reassign_stats: dict[str, float | int | bool] = {
        "enabled": False,
        "max_bucket_size": large_bucket_max_bucket_size,
        "candidate_beam_width": large_bucket_beam_width,
        "candidate_batch_size": large_bucket_batch_size,
        "fallback_collision_ratio": large_bucket_fallback_collision_ratio,
        "reassign_strategy": "suffix_only",
        "initial_bucket_max": 0,
        "initial_bucket_p95": 0.0,
        "large_bucket_count": 0,
        "overflow_item_count": 0,
        "reassigned_item_count": 0,
        "unresolved_item_count": 0,
        "resolved_large_bucket_count": 0,
        "unresolved_large_bucket_count": 0,
        "final_bucket_max": 0,
        "final_bucket_p95": 0.0,
        "elapsed_sec": 0.0,
    }
    large_bucket_result = reassign_large_bucket_rqkmeans_codes(
        bundle.embeddings,
        item_ids=bundle.item_ids,
        codebooks=fit_result.codebooks,
        codes=assigned_codes,
        codebook_size=config.codebook_size,
        max_bucket_size=large_bucket_max_bucket_size,
        beam_width=large_bucket_beam_width,
        batch_size=large_bucket_batch_size,
        fallback_collision_ratio=large_bucket_fallback_collision_ratio,
        device=str(config.device),
        logger=logger,
    )
    assigned_codes = large_bucket_result.codes
    large_bucket_reassign_stats = large_bucket_result.stats
    item_to_sid = {
        int(item_id): tuple(int(value) for value in sid_values)
        for item_id, sid_values in zip(bundle.item_ids, assigned_codes.tolist())
    }
    collision_stats = summarize_sid_collisions(item_to_sid)
    sid_level_count = infer_sid_level_count(item_to_sid)
    _validate_sid_level_count(
        sid_level_count=sid_level_count,
        config_num_codebooks=int(config.num_codebooks),
        codebook_count=len(fit_result.codebooks),
    )
    codebook_size_hint = tuple(int(value) for value in config.codebook_size[:sid_level_count])
    codebook_usage = summarize_level_usage(item_to_sid, codebook_size_hint)
    if indexer_path is None:
        all_item_ids = set(int(item_id) for item_id in bundle.item_ids)
    else:
        all_item_ids = {int(item_id) for item_id in load_indexer_item_map(indexer_path).values()}
    unknown_sid = _build_unknown_sid_tuple(codebook_size_hint)
    final_item_to_sid, missing_item_count = append_unknown_sid_items(
        item_to_sid,
        all_item_ids=all_item_ids,
        unknown_sid=unknown_sid,
    )
    final_stats = summarize_sid_collisions(final_item_to_sid)
    final_usage = summarize_level_usage(final_item_to_sid, codebook_size_hint)
    sid_to_items = build_sid_to_items(final_item_to_sid, key_levels=sid_level_count)
    logger.info(
        (
            "RQ-KMeans collision stats: initial_unique=%d initial_ratio=%.4f "
            "post_unique=%d post_ratio=%.4f bucket_mean=%.2f bucket_p95=%.2f bucket_max=%d"
        ),
        int(initial_collision_stats["unique_sid_count"]),
        float(initial_collision_stats["collision_ratio"]),
        int(collision_stats["unique_sid_count"]),
        float(collision_stats["collision_ratio"]),
        float(collision_stats["bucket_mean"]),
        float(collision_stats["bucket_p95"]),
        int(collision_stats["bucket_max"]),
    )
    logger.info(
        (
            "RQ-KMeans final stats with unknown SID: item_count=%d unique=%d collisions=%d "
            "collision_ratio=%.4f bucket_mean=%.2f bucket_median=%.2f bucket_p95=%.2f bucket_max=%d "
            "missing_embedding_items=%d unknown_sid=%s"
        ),
        int(final_stats["item_count"]),
        int(final_stats["unique_sid_count"]),
        int(final_stats["collision_count"]),
        float(final_stats["collision_ratio"]),
        float(final_stats["bucket_mean"]),
        float(final_stats["bucket_median"]),
        float(final_stats["bucket_p95"]),
        int(final_stats["bucket_max"]),
        int(missing_item_count),
        list(int(value) for value in unknown_sid),
    )
    for usage in fit_result.level_usage:
        logger.info(
            (
                "RQ-KMeans fitted codebook usage: level=%d used=%d total=%d usage_ratio=%.4f "
                "elapsed=%.2fs"
            ),
            int(usage["level"]),
            int(usage["used_codes"]),
            int(usage["total_codes"]),
            float(usage["usage_ratio"]),
            float(usage["elapsed_sec"]),
        )
    for usage in codebook_usage:
        logger.info(
            "RQ-KMeans assigned SID usage: level=%d used=%d total=%d usage_ratio=%.4f",
            int(usage["level"]),
            int(usage["used_codes"]),
            int(usage["total_codes"] or 0),
            float(usage["usage_ratio"] or 0.0),
        )
    for usage in final_usage:
        logger.info(
            "RQ-KMeans final SID usage: level=%d used=%d total=%d usage_ratio=%.4f",
            int(usage["level"]),
            int(usage["used_codes"]),
            int(usage["total_codes"] or 0),
            float(usage["usage_ratio"] or 0.0),
        )

    _save_codebooks(output_path, fit_result.codebooks, extra_arrays=fit_result.transform_arrays)
    item_sid_path.parent.mkdir(parents=True, exist_ok=True)
    sid_to_items_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(build_item_sid_table(final_item_to_sid), item_sid_path)
    dump_json(sid_to_items_path, sid_to_items)
    metadata = {
        "embedding_source": embedding_source,
        "item_count": int(bundle.embeddings.shape[0]),
        "input_dim": int(bundle.embeddings.shape[1]),
        "cluster_method": str(fit_result.cluster_method),
        "num_codebooks": int(config.num_codebooks),
        "codebook_size": list(config.codebook_size),
        "reconstruction_mse": float(fit_result.reconstruction_mse),
        "level_usage": fit_result.level_usage,
        "preprocessing": fit_result.preprocessing_metadata,
        "initial_collision_stats": initial_collision_stats,
        "large_bucket_reassign": large_bucket_reassign_stats,
        "collision_stats": collision_stats,
        "embedding_stats": bundle.metadata,
    }
    dump_json(metadata_path, metadata)
    report = {
        "cluster_method": str(fit_result.cluster_method),
        "sid_level_count": int(sid_level_count),
        "codebook_size": list(codebook_size_hint),
        "unknown_sid": [int(value) for value in unknown_sid],
        "missing_embedding_item_count": int(missing_item_count),
        "initial_quantization": initial_collision_stats,
        "large_bucket_reassign": large_bucket_reassign_stats,
        "quantization": collision_stats,
        "codebook_usage": codebook_usage,
        "rqkmeans_preprocessing": fit_result.preprocessing_metadata,
        "final_with_unknown_sid": final_stats,
        "final_codebook_usage": final_usage,
        "training_metadata": metadata,
        "embedding_metadata": bundle.metadata,
    }
    dump_json(report_path, report)
    logger.info("RQ-KMeans checkpoint saved: %s", output_path)
    logger.info("RQ-KMeans metadata saved: %s", metadata_path)
    logger.info("RQ-KMeans semantic ids saved: %s", item_sid_path)
    logger.info("RQ-KMeans sid_to_items saved: %s", sid_to_items_path)
    logger.info("RQ-KMeans report saved: %s", report_path)


if __name__ == "__main__":
    main()
