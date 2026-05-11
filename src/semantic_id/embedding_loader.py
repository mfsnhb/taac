from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import time

import torch

from src.item_feature.io import (
    load_indexer_item_map,
    load_mm_embeddings_with_item_ids,
    load_precomputed_embedding_parquet,
    preprocess_input_embeddings,
)


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class TokenizerEmbeddingBundle:
    item_ids: list[int]
    embeddings: torch.Tensor
    mm_embeddings: torch.Tensor | None
    item_feature_embeddings: torch.Tensor | None
    metadata: dict[str, float | int | str | bool]


def load_tokenizer_embeddings(
    mm_emb_path: str | Path,
    indexer_path: str | Path,
    mm_emb_batch_size: int = 200_000,
    mm_scan_log_every: int = 20,
    l2_normalize: bool = False,
) -> TokenizerEmbeddingBundle:
    started_at = time.perf_counter()
    LOGGER.info(
        "Loading RQ-VAE embeddings: mm_emb=%s indexer=%s",
        mm_emb_path,
        indexer_path,
    )
    indexer_item_map = load_indexer_item_map(indexer_path)
    item_ids, mm_embeddings = load_mm_embeddings_with_item_ids(
        mm_emb_path=mm_emb_path,
        indexer_item_map=indexer_item_map,
        batch_size=int(mm_emb_batch_size),
        log_every_batches=int(mm_scan_log_every),
    )
    embeddings, preprocessing_metadata = preprocess_input_embeddings(
        mm_embeddings,
        l2_normalize=bool(l2_normalize),
    )

    metadata: dict[str, float | int | str | bool] = {
        "item_count": int(len(item_ids)),
        "mm_dim": int(mm_embeddings.shape[1]),
        "embedding_dim": int(embeddings.shape[1]),
        "indexer_item_count": int(len(indexer_item_map)),
        "load_elapsed_sec": float(time.perf_counter() - started_at),
        **preprocessing_metadata,
    }
    LOGGER.info(
        "RQ-VAE embeddings ready: item_count=%d mm_dim=%d final_dim=%d elapsed=%.2fs",
        int(len(item_ids)),
        int(mm_embeddings.shape[1]),
        int(embeddings.shape[1]),
        time.perf_counter() - started_at,
    )
    return TokenizerEmbeddingBundle(
        item_ids=item_ids,
        embeddings=embeddings,
        mm_embeddings=mm_embeddings,
        item_feature_embeddings=None,
        metadata=metadata,
    )


def load_precomputed_tokenizer_embeddings(
    embedding_path: str | Path,
) -> TokenizerEmbeddingBundle:
    item_ids, embeddings, metadata = load_precomputed_embedding_parquet(embedding_path)
    return TokenizerEmbeddingBundle(
        item_ids=item_ids,
        embeddings=embeddings.to(dtype=torch.float32),
        mm_embeddings=None,
        item_feature_embeddings=None,
        metadata=metadata,
    )
