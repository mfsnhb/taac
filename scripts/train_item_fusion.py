from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

from _bootstrap import bootstrap

bootstrap()

from src.item_fusion.io import (
    DEFAULT_ITEM_FEATURE_IDS,
    feature_vocab_sizes,
    load_mm_embedding_store,
    load_indexer_item_map,
    load_indexer_feature_maps,
    load_item_sparse_feature_store,
    load_mm_embeddings_with_item_ids,
    preprocess_input_embeddings,
)
from src.item_fusion.trainer import (
    build_item_fusion_model,
    fit_item_fusion,
    item_fusion_config_from_dict,
)
from src.semantic_id.script_utils import resolve_input_l2_normalize, write_run_manifest
from src.utils.config import load_yaml
from src.utils.io import dump_json
from src.utils.logging import setup_logging


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", default=Path(__file__).resolve().parents[1] / "configs" / "item_fusion" / "item_fusion_default.yaml")
    parser.add_argument("--mm-emb-path", required=True, help="Primary mm embedding path, usually mm82_1024.")
    parser.add_argument("--aux-mm-emb-path", default=None, help="Optional auxiliary mm embedding path, e.g. mm81_32.")
    parser.add_argument("--item-feat-path", required=True)
    parser.add_argument("--indexer-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--mm-emb-batch-size", type=int, default=None)
    parser.add_argument("--mm-scan-log-every", type=int, default=None)
    parser.add_argument("--item-feat-batch-size", type=int, default=None)
    parser.add_argument("--item-feat-log-every", type=int, default=None)
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)
    config_dict = load_yaml(args.config)
    config_path = _resolve_path(args.config)
    output_path = _resolve_path(args.output_path)
    mm_emb_path = _resolve_path(args.mm_emb_path)
    aux_mm_emb_path = _resolve_path(args.aux_mm_emb_path) if args.aux_mm_emb_path else None
    item_feat_path = _resolve_path(args.item_feat_path)
    indexer_path = _resolve_path(args.indexer_path)
    input_l2_normalize = resolve_input_l2_normalize(config_dict)
    feature_ids = tuple(str(feature_id) for feature_id in config_dict.get("item_feature_ids", DEFAULT_ITEM_FEATURE_IDS))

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
    item_feat_batch_size = int(
        args.item_feat_batch_size
        if args.item_feat_batch_size is not None
        else config_dict.get("item_feat_batch_size", 200000)
    )
    item_feat_log_every = int(
        args.item_feat_log_every
        if args.item_feat_log_every is not None
        else config_dict.get("item_feat_log_every", 20)
    )

    indexer_item_map = load_indexer_item_map(indexer_path)
    mm_item_ids, mm_embeddings_raw = load_mm_embeddings_with_item_ids(
        mm_emb_path=mm_emb_path,
        indexer_item_map=indexer_item_map,
        batch_size=mm_emb_batch_size,
        log_every_batches=mm_scan_log_every,
    )
    mm_embeddings, mm_metadata = preprocess_input_embeddings(
        mm_embeddings_raw,
        l2_normalize=input_l2_normalize,
    )
    if aux_mm_emb_path is not None:
        aux_store = load_mm_embedding_store(
            mm_emb_path=aux_mm_emb_path,
            indexer_item_map=indexer_item_map,
            batch_size=mm_emb_batch_size,
            log_every_batches=mm_scan_log_every,
            source_name="aux_mm_emb",
        )
        aux_embeddings_np, has_aux_mm = aux_store.lookup_numpy(mm_item_ids)
        aux_mm_dim = int(aux_embeddings_np.shape[1])
        aux_embeddings = torch.from_numpy(aux_embeddings_np)
    else:
        aux_mm_dim = 0
        aux_embeddings = torch.zeros((mm_embeddings.shape[0], 0), dtype=torch.float32)
        has_aux_mm = np.zeros(mm_embeddings.shape[0], dtype=np.bool_)
    feature_maps = load_indexer_feature_maps(indexer_path=indexer_path, feature_ids=feature_ids)
    feature_store = load_item_sparse_feature_store(
        item_feat_path=item_feat_path,
        item_ids=mm_item_ids,
        feature_ids=feature_ids,
        feature_indexers=feature_maps,
        batch_size=item_feat_batch_size,
        log_every_batches=item_feat_log_every,
    )
    feature_matrix, has_item_feat = feature_store.lookup_numpy(mm_item_ids)
    feature_vocab = feature_vocab_sizes(feature_maps, feature_ids)
    config = item_fusion_config_from_dict(
        config_dict=config_dict,
        primary_mm_dim=int(mm_embeddings.shape[1]),
        aux_mm_dim=int(aux_mm_dim),
        feature_ids=feature_ids,
        feature_vocab_sizes=feature_vocab,
    )

    manifest_path = output_path.with_suffix(".manifest.json")
    metadata_path = output_path.with_suffix(".meta.json")
    manifest = {
        "script": "train_item_fusion.py",
        "argv": sys.argv,
        "config_path": str(config_path),
        "resolved_config": config_dict,
        "paths": {
            "mm_emb_path": str(mm_emb_path),
            "aux_mm_emb_path": None if aux_mm_emb_path is None else str(aux_mm_emb_path),
            "item_feat_path": str(item_feat_path),
            "indexer_path": str(indexer_path),
            "output_path": str(output_path),
            "metadata_path": str(metadata_path),
            "manifest_path": str(manifest_path),
        },
        "embedding": {
            "item_count": int(mm_embeddings.shape[0]),
            "primary_mm_dim": int(mm_embeddings.shape[1]),
            "aux_mm_dim": int(aux_mm_dim),
            "has_aux_mm_count": int(has_aux_mm.sum()),
            "has_aux_mm_ratio": float(has_aux_mm.mean()) if has_aux_mm.size > 0 else 0.0,
            "input_l2_normalize": bool(input_l2_normalize),
            "primary_mm_metadata": mm_metadata,
            "aux_mm_metadata": None if aux_mm_emb_path is None else aux_store.metadata,
            "item_feature_metadata": feature_store.metadata,
        },
        "item_fusion": {
            "feature_ids": list(feature_ids),
            "feature_vocab_sizes": list(feature_vocab),
            "field_dim": int(config.field_dim),
            "hidden_dim": int(config.hidden_dim),
            "fusion_dim": int(config.fusion_dim),
            "batch_size": int(config.batch_size),
            "epochs": int(config.epochs),
            "lr": float(config.lr),
            "weight_decay": float(config.weight_decay),
            "p_primary_drop": float(config.p_primary_drop),
            "p_aux_drop": float(config.p_aux_drop),
            "p_feat_drop": float(config.p_feat_drop),
            "fusion_recon_cosine_weight": float(config.fusion_recon_cosine_weight),
            "mm_recon_cosine_weight": float(config.mm_recon_cosine_weight),
            "aux_fusion_recon_cosine_weight": float(config.aux_fusion_recon_cosine_weight),
            "feat_distill_cosine_weight": float(config.feat_distill_cosine_weight),
            "feat_distill_mse_weight": float(config.feat_distill_mse_weight),
        },
    }
    write_run_manifest(logger=logger, path=manifest_path, manifest=manifest)

    model = build_item_fusion_model(config)
    fit_result = fit_item_fusion(
        model,
        primary_mm_embeddings=mm_embeddings,
        aux_mm_embeddings=aux_embeddings,
        feature_ids=torch.from_numpy(feature_matrix),
        has_aux_mm=torch.from_numpy(has_aux_mm),
        has_item_feat=torch.from_numpy(has_item_feat),
        config=config,
    )

    state_dict = fit_result.best_state_dict if fit_result.best_state_dict is not None else model.state_dict()
    cpu_state_dict = {
        key: value.detach().cpu().clone()
        for key, value in state_dict.items()
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cpu_state_dict, output_path)
    metadata = {
        "checkpoint_role": "best_loss",
        "best_loss": float(fit_result.best_loss),
        "best_epoch": int(fit_result.best_epoch),
        "mm_dim": int(config.primary_mm_dim),
        "primary_mm_dim": int(config.primary_mm_dim),
        "aux_mm_dim": int(config.aux_mm_dim),
        "fusion_dim": int(config.fusion_dim),
        "feature_ids": list(feature_ids),
        "feature_vocab_sizes": list(feature_vocab),
        "input_l2_normalize": bool(input_l2_normalize),
    }
    dump_json(metadata_path, metadata)
    logger.info("Item fusion checkpoint saved: %s", output_path)
    logger.info("Item fusion metadata saved: %s", metadata_path)


if __name__ == "__main__":
    main()
