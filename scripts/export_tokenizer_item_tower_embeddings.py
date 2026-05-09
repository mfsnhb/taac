from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from _bootstrap import bootstrap

bootstrap()

from src.generative.dataset import UserFeatureStore  # noqa: E402
from src.generative.item_tower import embed_item_ids_with_tower  # noqa: E402
from src.generative.script_utils import (  # noqa: E402
    build_generative_model,
    load_matching_state_dict_by_shape,
    resolve_item_feature_lookup_from_config,
)
from src.utils.config import load_yaml  # noqa: E402
from src.utils.io import dump_json  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _embedding_table(item_ids: torch.Tensor, embeddings: torch.Tensor) -> pa.Table:
    embedding_dim = int(embeddings.shape[1])
    embeddings = embeddings.detach().cpu().to(dtype=torch.float32).contiguous()
    emb_values = pa.array(embeddings.reshape(-1).numpy(), type=pa.float32())
    emb_column = pa.FixedSizeListArray.from_arrays(emb_values, embedding_dim)
    return pa.table(
        {
            "item_id": pa.array(item_ids.detach().cpu().to(dtype=torch.long).numpy(), type=pa.int64()),
            "emb": emb_column,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=Path(__file__).resolve().parents[1] / "configs" / "generative" / "sid_generator_gst.yaml",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--item-feat-path", required=True)
    parser.add_argument("--indexer-path", required=True)
    parser.add_argument("--mm81-emb-path")
    parser.add_argument("--mm82-emb-path")
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--tower", choices=["tokenizer", "retrieval"], default="tokenizer")
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--scanner-batch-size", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)

    config_path = _resolve_path(args.config)
    checkpoint_path = _resolve_path(args.checkpoint)
    item_feat_path = _resolve_path(args.item_feat_path)
    indexer_path = _resolve_path(args.indexer_path)
    mm81_emb_path = _resolve_path(args.mm81_emb_path) if args.mm81_emb_path else None
    mm82_emb_path = _resolve_path(args.mm82_emb_path) if args.mm82_emb_path else None
    output_path = _resolve_path(args.output_path)
    metadata_path = output_path.with_suffix(".meta.json")
    manifest_path = output_path.with_suffix(".manifest.json")

    config = load_yaml(config_path)
    config["architecture"] = "decoder_only"
    if args.device:
        config["device"] = str(args.device)
    device = torch.device(str(config.get("device", "cuda")))
    scanner_batch_size = int(args.scanner_batch_size or args.batch_size)

    item_feature_lookup, resolved_item_feat_path, resolved_indexer_path = resolve_item_feature_lookup_from_config(
        config=config,
        item_feat_arg_path=item_feat_path,
        indexer_arg_path=indexer_path,
        mm81_emb_arg_path=mm81_emb_path,
        mm82_emb_arg_path=mm82_emb_path,
        item_ids=(),
        scanner_batch_size=scanner_batch_size,
    )
    if item_feature_lookup is None:
        raise RuntimeError("Item tower export requires item_feature_lookup.")

    user_feature_store = UserFeatureStore.empty(
        sparse_feature_ids=tuple(str(value) for value in config.get("user_sparse_feature_ids", [])),
        array_feature_ids=tuple(str(value) for value in config.get("user_array_feature_ids", [])),
        array_max_len=int(config.get("user_array_max_len", 5)),
    )
    max_len = max(1, int(config.get("max_len", 100)))
    model = build_generative_model(
        architecture="decoder_only",
        config=config,
        sid_vocab_sizes=[2, 2, 2],
        action_vocab_size=int(config.get("action_vocab_size", 8)),
        max_seq_len=max_len + 1,
        user_feature_store=user_feature_store,
        item_feature_lookup=item_feature_lookup,
        item_tower_role=str(args.tower),
    ).to(device)
    load_matching_state_dict_by_shape(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device,
        logger=logger,
    )
    model.eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    item_ids = item_feature_lookup.item_ids.to(dtype=torch.long)
    written_count = 0
    batch_size = max(1, int(args.batch_size))
    try:
        with torch.no_grad():
            for start in range(0, int(item_ids.numel()), batch_size):
                end = min(start + batch_size, int(item_ids.numel()))
                batch_item_ids = item_ids[start:end].to(device=device)
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    batch_embeddings = embed_item_ids_with_tower(
                        model=model,
                        item_feature_lookup=item_feature_lookup,
                        item_ids=batch_item_ids,
                        tower=str(args.tower),
                    )
                table = _embedding_table(item_ids[start:end], batch_embeddings)
                if writer is None:
                    writer = pq.ParquetWriter(output_path, table.schema)
                writer.write_table(table)
                written_count += int(end - start)
                if written_count == int(end - start) or end == int(item_ids.numel()) or written_count % max(batch_size * 20, 1) == 0:
                    logger.info(
                        "Item tower export progress: tower=%s rows=%d/%d",
                        args.tower,
                        written_count,
                        int(item_ids.numel()),
                    )
    finally:
        if writer is not None:
            writer.close()

    metadata = {
        "script": "export_tokenizer_item_tower_embeddings.py",
        "argv": sys.argv,
        "checkpoint": str(checkpoint_path),
        "config": str(config_path),
        "item_feat_path": str(resolved_item_feat_path),
        "indexer_path": str(resolved_indexer_path),
        "item_count": int(written_count),
        "embedding_dim": int(getattr(model, "item_embedding_dim", 0)),
        "item_feature_ids": list(item_feature_lookup.feature_ids),
        "tokenizer_item_feature_ids": list(config.get("tokenizer_item_feature_ids", [])),
        "retrieval_item_feature_ids": list(config.get("retrieval_item_feature_ids", [])),
        "mm81_dim": int(item_feature_lookup.mm81_dim),
        "mm82_dim": int(item_feature_lookup.mm82_dim),
        "tower": str(args.tower),
        "source": "trained_tokenizer_item_tower",
    }
    dump_json(metadata_path, metadata)
    dump_json(manifest_path, metadata)
    logger.info(
        "Item tower embeddings exported: tower=%s output=%s rows=%d metadata=%s",
        args.tower,
        output_path,
        written_count,
        metadata_path,
    )


if __name__ == "__main__":
    main()
