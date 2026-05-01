from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from _bootstrap import bootstrap

bootstrap()

from src.item_fusion.io import (
    DEFAULT_ITEM_FEATURE_IDS,
    feature_vocab_sizes,
    iter_mm_embedding_batches,
    load_mm_embedding_store,
    load_indexer_feature_maps,
    load_indexer_item_map,
    load_item_sparse_feature_store,
)
from src.item_fusion.trainer import build_item_fusion_model, item_fusion_config_from_dict
from src.semantic_id.script_utils import resolve_input_l2_normalize, write_run_manifest
from src.utils.config import load_yaml
from src.utils.io import dump_json, load_json
from src.utils.logging import setup_logging


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _embedding_table(
    *,
    item_ids: np.ndarray,
    embeddings: np.ndarray,
    has_primary_mm: np.ndarray,
    has_aux_mm: np.ndarray,
    has_item_feat: np.ndarray,
    fusion_source: np.ndarray,
) -> pa.Table:
    embedding_dim = int(embeddings.shape[1])
    emb_values = pa.array(embeddings.reshape(-1), type=pa.float32())
    emb_column = pa.FixedSizeListArray.from_arrays(emb_values, embedding_dim)
    return pa.table(
        {
            "item_id": pa.array(item_ids, type=pa.int64()),
            "emb": emb_column,
            "has_mm": pa.array((has_primary_mm | has_aux_mm), type=pa.bool_()),
            "has_primary_mm": pa.array(has_primary_mm, type=pa.bool_()),
            "has_aux_mm": pa.array(has_aux_mm, type=pa.bool_()),
            "has_item_feat": pa.array(has_item_feat, type=pa.bool_()),
            "fusion_source": pa.array(fusion_source, type=pa.int8()),
        }
    )


def _encode_batch(
    *,
    model: torch.nn.Module,
    device: torch.device,
    primary_mm_embeddings: np.ndarray,
    aux_mm_embeddings: np.ndarray,
    feature_ids: np.ndarray,
    has_primary_mm: np.ndarray,
    has_aux_mm: np.ndarray,
    has_item_feat: np.ndarray,
    input_l2_normalize: bool,
) -> np.ndarray:
    primary_mm_tensor = torch.from_numpy(primary_mm_embeddings).to(device=device, dtype=torch.float32)
    if input_l2_normalize:
        primary_mm_tensor = torch.nn.functional.normalize(primary_mm_tensor, p=2.0, dim=-1, eps=1e-12)
    aux_mm_tensor = torch.from_numpy(aux_mm_embeddings).to(device=device, dtype=torch.float32)
    feature_tensor = torch.from_numpy(feature_ids).to(device=device, dtype=torch.long)
    has_primary_tensor = torch.from_numpy(has_primary_mm).to(device=device, dtype=torch.bool)
    has_aux_tensor = torch.from_numpy(has_aux_mm).to(device=device, dtype=torch.bool)
    has_item_feat_tensor = torch.from_numpy(has_item_feat).to(device=device, dtype=torch.bool)
    with torch.no_grad():
        output = model(
            primary_mm_embeddings=primary_mm_tensor,
            aux_mm_embeddings=aux_mm_tensor,
            feature_ids=feature_tensor,
            has_primary_mm=has_primary_tensor,
            has_aux_mm=has_aux_tensor,
            has_item_feat=has_item_feat_tensor,
        )
    return output.fused_embeddings.detach().cpu().numpy().astype(np.float32, copy=False)


def _fusion_source_code(
    *,
    has_primary_mm: np.ndarray,
    has_aux_mm: np.ndarray,
    has_item_feat: np.ndarray,
) -> np.ndarray:
    return (
        has_primary_mm.astype(np.int8)
        + 2 * has_item_feat.astype(np.int8)
        + 4 * has_aux_mm.astype(np.int8)
    ).astype(np.int8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", default=Path(__file__).resolve().parents[1] / "configs" / "item_fusion" / "item_fusion_default.yaml")
    parser.add_argument("--mm-emb-path", required=True, help="Primary mm embedding path, usually mm82_1024.")
    parser.add_argument("--aux-mm-emb-path", default=None, help="Optional auxiliary mm embedding path, e.g. mm81_32.")
    parser.add_argument("--item-feat-path", required=True)
    parser.add_argument("--indexer-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--mm-emb-batch-size", type=int, default=None)
    parser.add_argument("--mm-scan-log-every", type=int, default=None)
    parser.add_argument("--item-feat-batch-size", type=int, default=None)
    parser.add_argument("--item-feat-log-every", type=int, default=None)
    parser.add_argument("--export-batch-size", type=int, default=32768)
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)
    config_dict = load_yaml(args.config)
    config_path = _resolve_path(args.config)
    primary_mm_path = _resolve_path(args.mm_emb_path)
    aux_mm_path = _resolve_path(args.aux_mm_emb_path) if args.aux_mm_emb_path else None
    item_feat_path = _resolve_path(args.item_feat_path)
    indexer_path = _resolve_path(args.indexer_path)
    checkpoint_path = _resolve_path(args.checkpoint)
    output_path = _resolve_path(args.output_path)
    manifest_path = output_path.with_suffix(".manifest.json")
    metadata_path = output_path.with_suffix(".meta.json")
    input_l2_normalize = resolve_input_l2_normalize(config_dict)
    feature_ids = tuple(str(feature_id) for feature_id in config_dict.get("item_feature_ids", DEFAULT_ITEM_FEATURE_IDS))

    checkpoint_metadata = load_json(checkpoint_path.with_suffix(".meta.json"))
    feature_maps = load_indexer_feature_maps(indexer_path=indexer_path, feature_ids=feature_ids)
    feature_vocab = feature_vocab_sizes(feature_maps, feature_ids)
    indexer_item_map = load_indexer_item_map(indexer_path)
    all_item_ids = sorted(int(item_id) for item_id in indexer_item_map.values())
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
    aux_store = None
    if aux_mm_path is not None:
        aux_store = load_mm_embedding_store(
            mm_emb_path=aux_mm_path,
            indexer_item_map=indexer_item_map,
            batch_size=mm_emb_batch_size,
            log_every_batches=mm_scan_log_every,
            source_name="aux_mm_emb",
        )
    feature_store = load_item_sparse_feature_store(
        item_feat_path=item_feat_path,
        item_ids=all_item_ids,
        feature_ids=feature_ids,
        feature_indexers=feature_maps,
        batch_size=int(
            args.item_feat_batch_size
            if args.item_feat_batch_size is not None
            else config_dict.get("item_feat_batch_size", 200000)
        ),
        log_every_batches=int(
            args.item_feat_log_every
            if args.item_feat_log_every is not None
            else config_dict.get("item_feat_log_every", 20)
        ),
    )
    config = item_fusion_config_from_dict(
        config_dict=config_dict,
        primary_mm_dim=int(checkpoint_metadata.get("primary_mm_dim", checkpoint_metadata["mm_dim"])),
        aux_mm_dim=int(checkpoint_metadata.get("aux_mm_dim", 0)),
        feature_ids=feature_ids,
        feature_vocab_sizes=feature_vocab,
    )

    if list(checkpoint_metadata.get("feature_ids", [])) != list(feature_ids):
        raise ValueError(
            f"Item fusion checkpoint feature_ids mismatch: ckpt={checkpoint_metadata.get('feature_ids')} "
            f"config={list(feature_ids)}"
        )
    if config.aux_mm_dim > 0 and aux_store is None:
        raise ValueError("Item fusion checkpoint expects auxiliary mm embeddings, but --aux-mm-emb-path was not provided.")
    if aux_store is not None and aux_store.embedding_dim != int(config.aux_mm_dim):
        raise ValueError(
            f"Aux mm dim mismatch: checkpoint={int(config.aux_mm_dim)} current={int(aux_store.embedding_dim)}"
        )

    model = build_item_fusion_model(config)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    device = torch.device(config.device)
    model.to(device)
    model.eval()

    export_batch_size = max(1, int(args.export_batch_size))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None

    sorted_item_ids = feature_store.item_ids
    written_mask = np.zeros(len(sorted_item_ids), dtype=np.bool_)
    written_count = 0
    primary_mm_written_count = 0
    aux_only_written_count = 0
    feat_only_written_count = 0

    manifest = {
        "script": "build_item_fusion_embeddings.py",
        "argv": sys.argv,
        "config_path": str(config_path),
        "resolved_config": config_dict,
        "paths": {
            "mm_emb_path": str(primary_mm_path),
            "aux_mm_emb_path": None if aux_mm_path is None else str(aux_mm_path),
            "item_feat_path": str(item_feat_path),
            "indexer_path": str(indexer_path),
            "checkpoint": str(checkpoint_path),
            "output_path": str(output_path),
            "metadata_path": str(metadata_path),
            "manifest_path": str(manifest_path),
        },
        "item_fusion": {
            "feature_ids": list(feature_ids),
            "feature_vocab_sizes": list(feature_vocab),
            "primary_mm_dim": int(config.primary_mm_dim),
            "aux_mm_dim": int(config.aux_mm_dim),
            "fusion_dim": int(config.fusion_dim),
            "input_l2_normalize": bool(input_l2_normalize),
        },
    }
    write_run_manifest(logger=logger, path=manifest_path, manifest=manifest)

    for batch_index, batch in enumerate(
        iter_mm_embedding_batches(
            mm_emb_path=primary_mm_path,
            indexer_item_map=indexer_item_map,
            batch_size=mm_emb_batch_size,
            log_every_batches=mm_scan_log_every,
        ),
        start=1,
    ):
        feature_ids_np, has_feat_np = feature_store.lookup_numpy(batch.item_ids)
        if aux_store is not None:
            aux_embeddings_np, has_aux_np = aux_store.lookup_numpy(batch.item_ids)
        else:
            aux_embeddings_np = np.zeros((len(batch.item_ids), 0), dtype=np.float32)
            has_aux_np = np.zeros(len(batch.item_ids), dtype=np.bool_)

        for start in range(0, len(batch.item_ids), export_batch_size):
            end = min(start + export_batch_size, len(batch.item_ids))
            batch_item_ids = batch.item_ids[start:end]
            batch_primary_mm = batch.embeddings[start:end]
            batch_aux_mm = aux_embeddings_np[start:end]
            batch_features = feature_ids_np[start:end]
            batch_has_feat = has_feat_np[start:end]
            batch_has_primary = np.ones(len(batch_item_ids), dtype=np.bool_)
            batch_has_aux = has_aux_np[start:end]
            fused = _encode_batch(
                model=model,
                device=device,
                primary_mm_embeddings=batch_primary_mm,
                aux_mm_embeddings=batch_aux_mm,
                feature_ids=batch_features,
                has_primary_mm=batch_has_primary,
                has_aux_mm=batch_has_aux,
                has_item_feat=batch_has_feat,
                input_l2_normalize=bool(input_l2_normalize),
            )
            table = _embedding_table(
                item_ids=batch_item_ids,
                embeddings=fused,
                has_primary_mm=batch_has_primary,
                has_aux_mm=batch_has_aux,
                has_item_feat=batch_has_feat,
                fusion_source=_fusion_source_code(
                    has_primary_mm=batch_has_primary,
                    has_aux_mm=batch_has_aux,
                    has_item_feat=batch_has_feat,
                ),
            )
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema)
            writer.write_table(table)
            positions = np.searchsorted(sorted_item_ids, batch_item_ids)
            written_mask[positions] = True
            written_count += int(len(batch_item_ids))
            primary_mm_written_count += int(len(batch_item_ids))
        if batch_index == 1 or batch_index % 20 == 0:
            logger.info(
                "item fusion export primary-mm progress: batch=%d written_count=%d",
                batch_index,
                written_count,
            )

    if aux_store is not None:
        remaining_aux_embeddings, remaining_has_aux = aux_store.lookup_numpy(sorted_item_ids)
    else:
        remaining_aux_embeddings = np.zeros((len(sorted_item_ids), 0), dtype=np.float32)
        remaining_has_aux = np.zeros(len(sorted_item_ids), dtype=np.bool_)

    remaining_positions = np.nonzero((~written_mask) & (feature_store.has_item_feat | remaining_has_aux))[0]
    for start in range(0, len(remaining_positions), export_batch_size):
        end = min(start + export_batch_size, len(remaining_positions))
        rows = remaining_positions[start:end]
        batch_item_ids = sorted_item_ids[rows]
        batch_features = feature_store.feature_matrix[rows]
        batch_has_feat = feature_store.has_item_feat[rows]
        batch_has_primary = np.zeros(len(batch_item_ids), dtype=np.bool_)
        batch_primary_mm = np.zeros((len(batch_item_ids), int(config.primary_mm_dim)), dtype=np.float32)
        batch_aux_mm = remaining_aux_embeddings[rows]
        batch_has_aux = remaining_has_aux[rows]
        fused = _encode_batch(
            model=model,
            device=device,
            primary_mm_embeddings=batch_primary_mm,
            aux_mm_embeddings=batch_aux_mm,
            feature_ids=batch_features,
            has_primary_mm=batch_has_primary,
            has_aux_mm=batch_has_aux,
            has_item_feat=batch_has_feat,
            input_l2_normalize=bool(input_l2_normalize),
        )
        table = _embedding_table(
            item_ids=batch_item_ids,
            embeddings=fused,
            has_primary_mm=batch_has_primary,
            has_aux_mm=batch_has_aux,
            has_item_feat=batch_has_feat,
            fusion_source=_fusion_source_code(
                has_primary_mm=batch_has_primary,
                has_aux_mm=batch_has_aux,
                has_item_feat=batch_has_feat,
            ),
        )
        if writer is None:
            writer = pq.ParquetWriter(output_path, table.schema)
        writer.write_table(table)
        written_mask[rows] = True
        written_count += int(len(batch_item_ids))
        feat_only_written_count += int(batch_has_feat.sum())
        aux_only_written_count += int((~batch_has_feat & batch_has_aux).sum())

    if writer is not None:
        writer.close()
    else:
        raise ValueError("No item fusion embeddings were written.")

    metadata = {
        "item_count": int(written_count),
        "primary_mm_written_count": int(primary_mm_written_count),
        "aux_only_written_count": int(aux_only_written_count),
        "feat_only_written_count": int(feat_only_written_count),
        "missing_item_count": int((~written_mask).sum()),
        "mm_dim": int(config.primary_mm_dim),
        "primary_mm_dim": int(config.primary_mm_dim),
        "aux_mm_dim": int(config.aux_mm_dim),
        "fusion_dim": int(config.fusion_dim),
        "feature_ids": list(feature_ids),
        "feature_vocab_sizes": list(feature_vocab),
        "input_l2_normalize": bool(input_l2_normalize),
        "feature_store_metadata": feature_store.metadata,
        "aux_mm_metadata": None if aux_store is None else aux_store.metadata,
    }
    dump_json(metadata_path, metadata)
    logger.info("Item fusion embeddings saved: %s", output_path)
    logger.info("Item fusion metadata saved: %s", metadata_path)


if __name__ == "__main__":
    main()
