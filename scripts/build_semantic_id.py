from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch

from _bootstrap import bootstrap

bootstrap()

from src.semantic_id.embedding_loader import (
    load_indexer_item_map,
    load_precomputed_tokenizer_embeddings,
    load_tokenizer_embeddings,
)
from src.semantic_id.index import (
    build_sid_to_items,
    summarize_sid_collisions,
)
from src.semantic_id.script_utils import (
    append_unknown_sid_items,
    build_item_sid_table,
    infer_sid_level_count,
    resolve_input_l2_normalize,
    summarize_level_usage,
    write_run_manifest,
)
from src.semantic_id.tokenizer import build_item_to_sid, rebalance_colliding_item_to_sid
from src.semantic_id.trainer import RqvaeConfig, build_rqvae, rqvae_config_from_dict
from src.utils.config import load_yaml
from src.utils.io import dump_json, load_json
from src.utils.logging import setup_logging


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _infer_codebook_size_hint(
    item_to_sid: dict[int, tuple[int, ...]],
    *,
    base_codebook_size: tuple[int, ...],
) -> tuple[int, ...]:
    if not item_to_sid:
        return tuple(int(size) for size in base_codebook_size)
    sid_values = list(item_to_sid.values())
    sid_level_count = len(sid_values[0])
    output: list[int] = []
    for sid_idx in range(sid_level_count):
        used_upper_bound = int(max(value[sid_idx] for value in sid_values)) + 1
        if sid_idx < len(base_codebook_size):
            output.append(max(int(base_codebook_size[sid_idx]), used_upper_bound))
        else:
            output.append(used_upper_bound)
    return tuple(output)


def _build_unknown_sid_tuple(*, sid_level_count: int, base_codebook_size: tuple[int, ...]) -> tuple[int, ...]:
    if sid_level_count <= len(base_codebook_size):
        return tuple(int(base_codebook_size[level_idx]) for level_idx in range(int(sid_level_count)))
    output = [int(size) for size in base_codebook_size]
    while len(output) < int(sid_level_count):
        output.append(0)
    return tuple(output)


def _build_semantic_id_manifest(
    *,
    argv: list[str],
    config_dict: dict[str, object],
    config_path: Path,
    mm_emb_path: Path | None,
    indexer_path: Path,
    embedding_path: Path | None,
    rqvae_ckpt_path: Path,
    item_sid_path: Path,
    sid_to_items_path: Path,
    report_path: Path,
    manifest_path: Path,
    embedding_bundle_item_count: int,
    embedding_bundle_input_dim: int,
    embedding_metadata: dict[str, object],
    input_l2_normalize: bool,
    config: RqvaeConfig,
) -> dict[str, object]:
    return {
        "script": "build_semantic_id.py",
        "argv": argv,
        "config_path": str(config_path),
        "resolved_config": config_dict,
        "paths": {
            "mm_emb_path": None if mm_emb_path is None else str(mm_emb_path),
            "indexer_path": str(indexer_path),
            "embedding_path": None if embedding_path is None else str(embedding_path),
            "rqvae_ckpt": str(rqvae_ckpt_path),
            "item_sid_path": str(item_sid_path),
            "sid_to_items_path": str(sid_to_items_path),
            "report_path": str(report_path),
            "manifest_path": str(manifest_path),
        },
        "embedding": {
            "item_count": int(embedding_bundle_item_count),
            "input_dim": int(embedding_bundle_input_dim),
            "preprocessing": embedding_metadata,
            "input_l2_normalize": bool(input_l2_normalize) if embedding_path is None else None,
        },
        "rqvae": {
            "model_type": str(config.model_type),
            "latent_dim": int(config.latent_dim),
            "num_codebooks": int(config.num_codebooks),
            "codebook_size": list(config.codebook_size),
            "encode_batch_size": int(config.encode_batch_size),
            "latent_l2_normalize": bool(config.latent_l2_normalize),
            "checkpoint_validation": {
                "expected_input_dim": int(config.input_dim),
                "expected_model_type": str(config.model_type),
                "expected_latent_dim": int(config.latent_dim),
            },
        },
        "semantic_id": {
            "collision_reassign_enabled": bool(config_dict.get("collision_reassign_enabled", True)),
            "collision_reassign_beam_width": int(config_dict.get("collision_reassign_beam_width", 8)),
            "collision_reassign_batch_size": int(config_dict.get("collision_reassign_batch_size", 2048)),
            "unknown_sid_strategy": "append_missing_items_and_item0",
        },
    }


def _validate_checkpoint_metadata(
    *,
    rqvae_ckpt_path: Path,
    config: RqvaeConfig,
) -> None:
    meta_path = rqvae_ckpt_path.with_suffix(".meta.json")
    if not meta_path.exists():
        return
    metadata = load_json(meta_path)
    checkpoint_input_dim = metadata.get("input_dim")
    expected_input_dim = int(config.input_dim)
    if checkpoint_input_dim is not None and int(checkpoint_input_dim) != expected_input_dim:
        raise ValueError(
            "RQ-VAE checkpoint input_dim mismatch: "
            f"checkpoint={checkpoint_input_dim} expected={expected_input_dim} ckpt={rqvae_ckpt_path}"
        )
    checkpoint_model_type = metadata.get("model_type")
    if checkpoint_model_type is not None and str(checkpoint_model_type).strip().lower() != str(config.model_type):
        raise ValueError(
            "RQ-VAE checkpoint model_type mismatch: "
            f"checkpoint={checkpoint_model_type} expected={config.model_type} ckpt={rqvae_ckpt_path}"
        )
    checkpoint_latent_dim = metadata.get("latent_dim")
    if checkpoint_latent_dim is not None and int(checkpoint_latent_dim) != int(config.latent_dim):
        raise ValueError(
            "RQ-VAE checkpoint latent_dim mismatch: "
            f"checkpoint={checkpoint_latent_dim} expected={config.latent_dim} ckpt={rqvae_ckpt_path}"
        )


def _build_semantic_id_report(
    *,
    sid_level_count: int,
    unknown_sid: tuple[int, ...],
    missing_item_count: int,
    collision_reassign_enabled: bool,
    collision_reassign_stats: dict[str, int],
    initial_stats: dict[str, float | int],
    initial_usage: list[dict[str, float | int | None]],
    post_reassign_stats: dict[str, float | int],
    post_reassign_usage: list[dict[str, float | int | None]],
    final_stats: dict[str, float | int],
    final_usage: list[dict[str, float | int | None]],
    embedding_metadata: dict[str, object],
) -> dict[str, object]:
    return {
        "sid_level_count": int(sid_level_count),
        "unknown_sid": [int(value) for value in unknown_sid],
        "missing_mm_embedding_item_count": int(missing_item_count),
        "collision_reassign_enabled": bool(collision_reassign_enabled),
        "collision_reassign": collision_reassign_stats,
        "initial_quantization": initial_stats,
        "initial_codebook_usage": initial_usage,
        "post_reassignment": post_reassign_stats,
        "post_reassignment_codebook_usage": post_reassign_usage,
        "final_with_unknown_sid": final_stats,
        "final_codebook_usage": final_usage,
        "embedding_metadata": embedding_metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mm-emb-path", default=None)
    parser.add_argument("--indexer-path", required=True)
    parser.add_argument("--rqvae-ckpt", required=True)
    parser.add_argument("--embedding-path", default=None)
    parser.add_argument("--embedding-source", default=None)
    parser.add_argument("--mm-emb-batch-size", type=int, default=None)
    parser.add_argument("--mm-scan-log-every", type=int, default=None)
    parser.add_argument("--config", default=Path(__file__).resolve().parents[1] / "configs" / "rqvae" / "rqvae_mm81_default.yaml")
    parser.add_argument("--item-sid-path", required=True)
    parser.add_argument("--sid-to-items-path", required=True)
    parser.add_argument("--report-path", required=True)
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)

    config_dict = load_yaml(args.config)
    input_l2_normalize = resolve_input_l2_normalize(config_dict)
    config_path = _resolve_path(args.config)
    mm_emb_path = _resolve_path(args.mm_emb_path) if args.mm_emb_path else None
    embedding_path = _resolve_path(args.embedding_path) if args.embedding_path else None
    indexer_path = _resolve_path(args.indexer_path)
    rqvae_ckpt_path = _resolve_path(args.rqvae_ckpt)
    item_sid_path = _resolve_path(args.item_sid_path)
    sid_to_items_path = _resolve_path(args.sid_to_items_path)
    report_path = _resolve_path(args.report_path)
    manifest_path = report_path.with_suffix(".manifest.json")
    indexer_item_map = load_indexer_item_map(indexer_path)
    all_item_ids = {int(item_id) for item_id in indexer_item_map.values()}
    if embedding_path is not None:
        logger.info(
            "Building semantic IDs from precomputed embeddings: embedding_path=%s source=%s",
            embedding_path,
            str(args.embedding_source or "precomputed_parquet"),
        )
        embedding_bundle = load_precomputed_tokenizer_embeddings(embedding_path)
    else:
        if mm_emb_path is None:
            raise ValueError("Either --embedding-path or --mm-emb-path must be provided.")
        mm_emb_batch_size = int(
            args.mm_emb_batch_size
            if args.mm_emb_batch_size is not None
            else config_dict.get("mm_emb_batch_size", 200000)
        )
        mm_scan_log_every = int(
            args.mm_scan_log_every
            if args.mm_scan_log_every is not None
            else config_dict.get("mm_scan_log_every", 20)
        )
        embedding_bundle = load_tokenizer_embeddings(
            mm_emb_path=mm_emb_path,
            indexer_path=indexer_path,
            mm_emb_batch_size=mm_emb_batch_size,
            mm_scan_log_every=mm_scan_log_every,
            l2_normalize=input_l2_normalize,
        )
    logger.info(
        "Build semantic IDs from embeddings: items=%d dim=%d",
        len(embedding_bundle.item_ids),
        int(embedding_bundle.embeddings.shape[1]),
    )

    config = rqvae_config_from_dict(
        config_dict=config_dict,
        input_dim=int(embedding_bundle.embeddings.shape[1]),
    )
    manifest = _build_semantic_id_manifest(
        argv=sys.argv,
        config_dict=config_dict,
        config_path=config_path,
        mm_emb_path=mm_emb_path,
        indexer_path=indexer_path,
        embedding_path=embedding_path,
        rqvae_ckpt_path=rqvae_ckpt_path,
        item_sid_path=item_sid_path,
        sid_to_items_path=sid_to_items_path,
        report_path=report_path,
        manifest_path=manifest_path,
        embedding_bundle_item_count=int(embedding_bundle.embeddings.shape[0]),
        embedding_bundle_input_dim=int(embedding_bundle.embeddings.shape[1]),
        embedding_metadata=embedding_bundle.metadata,
        input_l2_normalize=bool(input_l2_normalize),
        config=config,
    )
    write_run_manifest(logger=logger, path=manifest_path, manifest=manifest)

    model = build_rqvae(config)
    _validate_checkpoint_metadata(
        rqvae_ckpt_path=rqvae_ckpt_path,
        config=config,
    )
    state_dict = torch.load(rqvae_ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.to(config.device)
    item_to_sid = build_item_to_sid(
        model,
        embedding_bundle.item_ids,
        embedding_bundle.embeddings,
        batch_size=config.encode_batch_size,
    )
    if not item_to_sid:
        raise ValueError("No semantic IDs were generated; check mm-emb/indexer overlap and rqvae checkpoint.")
    initial_stats = summarize_sid_collisions(item_to_sid=item_to_sid)
    initial_usage = summarize_level_usage(item_to_sid=item_to_sid, codebook_size_hint=config.codebook_size)
    collision_reassign_enabled = bool(config_dict.get("collision_reassign_enabled", True))
    collision_reassign_stats = {
        "collision_group_count": 0,
        "colliding_item_count": 0,
        "candidate_beam_width": int(config_dict.get("collision_reassign_beam_width", 8)),
        "candidate_batch_size": int(config_dict.get("collision_reassign_batch_size", 2048)),
        "reassigned_item_count": 0,
        "resolved_group_count": 0,
        "unresolved_group_count": 0,
    }
    if collision_reassign_enabled:
        item_to_sid, collision_reassign_stats = rebalance_colliding_item_to_sid(
            model=model,
            item_ids=embedding_bundle.item_ids,
            embeddings=embedding_bundle.embeddings,
            item_to_sid=item_to_sid,
            beam_width=int(config_dict.get("collision_reassign_beam_width", 8)),
            batch_size=int(config_dict.get("collision_reassign_batch_size", 2048)),
            logger=logger,
        )
    post_reassign_stats = summarize_sid_collisions(item_to_sid=item_to_sid)
    post_reassign_usage = summarize_level_usage(item_to_sid=item_to_sid, codebook_size_hint=config.codebook_size)
    sid_level_count = infer_sid_level_count(item_to_sid)
    unknown_sid = _build_unknown_sid_tuple(
        sid_level_count=sid_level_count,
        base_codebook_size=config.codebook_size,
    )
    item_to_sid, missing_item_count = append_unknown_sid_items(
        item_to_sid=item_to_sid,
        all_item_ids=all_item_ids,
        unknown_sid=unknown_sid,
    )
    logger.info(
        "Unknown SID appended: unknown_sid=%s missing_mm_embedding_item_count=%d total_item_sid_rows=%d",
        list(unknown_sid),
        int(missing_item_count),
        int(len(item_to_sid)),
    )

    if sid_level_count < 2:
        raise ValueError(f"Expected at least 2 SID levels, but got {sid_level_count}.")
    sid_to_items = build_sid_to_items(item_to_sid, key_levels=sid_level_count)
    final_stats = summarize_sid_collisions(item_to_sid=item_to_sid)
    final_codebook_hint = _infer_codebook_size_hint(
        item_to_sid=item_to_sid,
        base_codebook_size=config.codebook_size,
    )
    final_usage = summarize_level_usage(
        item_to_sid=item_to_sid,
        codebook_size_hint=final_codebook_hint,
    )

    item_sid_path.parent.mkdir(parents=True, exist_ok=True)
    sid_to_items_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    table = build_item_sid_table(item_to_sid)
    pq.write_table(table, item_sid_path)
    dump_json(sid_to_items_path, sid_to_items)
    report = _build_semantic_id_report(
        sid_level_count=int(sid_level_count),
        unknown_sid=unknown_sid,
        missing_item_count=int(missing_item_count),
        collision_reassign_enabled=bool(collision_reassign_enabled),
        collision_reassign_stats=collision_reassign_stats,
        initial_stats=initial_stats,
        initial_usage=initial_usage,
        post_reassign_stats=post_reassign_stats,
        post_reassign_usage=post_reassign_usage,
        final_stats=final_stats,
        final_usage=final_usage,
        embedding_metadata=embedding_bundle.metadata,
    )
    dump_json(report_path, report)
    logger.info(
        "Semantic ID build completed: item_sid=%s sid_to_items=%s report=%s manifest=%s",
        item_sid_path,
        sid_to_items_path,
        report_path,
        manifest_path,
    )


if __name__ == "__main__":
    main()
