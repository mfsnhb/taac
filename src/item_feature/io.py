from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import pickle
import time
from typing import Any, Iterator

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import torch
import torch.nn.functional as F

from src.utils.parsing import safe_int


DEFAULT_ITEM_FEATURE_IDS: tuple[str, ...] = (
    "100",
    "101",
    "102",
    "112",
    "114",
    "115",
    "116",
    "117",
    "118",
    "119",
    "120",
    "121",
    "122",
)

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class MmEmbeddingBatch:
    item_ids: np.ndarray
    embeddings: np.ndarray


@dataclass(slots=True)
class ItemSparseFeatureStore:
    item_ids: np.ndarray
    feature_ids: tuple[str, ...]
    feature_matrix: np.ndarray
    has_item_feat: np.ndarray
    metadata: dict[str, float | int]

    def lookup_numpy(
        self,
        item_ids: np.ndarray | list[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        requested = np.asarray(item_ids, dtype=np.int64)
        output_features = np.zeros((len(requested), self.feature_matrix.shape[1]), dtype=self.feature_matrix.dtype)
        output_has_feat = np.zeros(len(requested), dtype=np.bool_)
        if requested.size == 0 or self.item_ids.size == 0:
            return output_features, output_has_feat

        positions = np.searchsorted(self.item_ids, requested)
        valid = positions < len(self.item_ids)
        if bool(valid.any()):
            valid_rows = np.nonzero(valid)[0]
            valid_positions = positions[valid_rows]
            equal_mask = self.item_ids[valid_positions] == requested[valid_rows]
            if bool(equal_mask.any()):
                source_rows = valid_rows[equal_mask]
                source_positions = valid_positions[equal_mask]
                output_features[source_rows] = self.feature_matrix[source_positions]
                output_has_feat[source_rows] = self.has_item_feat[source_positions]
        return output_features, output_has_feat


@dataclass(slots=True)
class DenseEmbeddingStore:
    item_ids: np.ndarray
    embeddings: np.ndarray
    metadata: dict[str, float | int | str | bool]

    @property
    def embedding_dim(self) -> int:
        if self.embeddings.ndim != 2:
            return 0
        return int(self.embeddings.shape[1])

    def lookup_numpy(
        self,
        item_ids: np.ndarray | list[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        requested = np.asarray(item_ids, dtype=np.int64)
        output_embeddings = np.zeros((len(requested), self.embedding_dim), dtype=np.float32)
        output_has_embedding = np.zeros(len(requested), dtype=np.bool_)
        if requested.size == 0 or self.item_ids.size == 0 or self.embedding_dim <= 0:
            return output_embeddings, output_has_embedding

        positions = np.searchsorted(self.item_ids, requested)
        valid = positions < len(self.item_ids)
        if bool(valid.any()):
            valid_rows = np.nonzero(valid)[0]
            valid_positions = positions[valid_rows]
            equal_mask = self.item_ids[valid_positions] == requested[valid_rows]
            if bool(equal_mask.any()):
                source_rows = valid_rows[equal_mask]
                source_positions = valid_positions[equal_mask]
                output_embeddings[source_rows] = self.embeddings[source_positions]
                output_has_embedding[source_rows] = True
        return output_embeddings, output_has_embedding



def _metadata_matches(payload: dict[str, Any], expected_metadata: dict[str, Any]) -> bool:
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        return False
    for key, expected_value in expected_metadata.items():
        if metadata.get(key) != expected_value:
            return False
    return True


def load_item_sparse_feature_store_cache(
    cache_path: str | Path,
    *,
    expected_metadata: dict[str, Any],
) -> ItemSparseFeatureStore | None:
    path = Path(cache_path)
    if not path.exists():
        return None
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or not _metadata_matches(payload, expected_metadata):
        LOGGER.info("Item sparse feature cache stale: path=%s", path)
        return None
    feature_ids = tuple(str(value) for value in payload["feature_ids"])
    store = ItemSparseFeatureStore(
        item_ids=payload["item_ids"].detach().cpu().numpy().astype(np.int64, copy=False),
        feature_ids=feature_ids,
        feature_matrix=payload["feature_matrix"].detach().cpu().numpy().astype(np.int64, copy=False),
        has_item_feat=payload["has_item_feat"].detach().cpu().numpy().astype(np.bool_, copy=False),
        metadata=dict(payload.get("store_metadata", {})),
    )
    LOGGER.info("Item sparse feature cache hit: path=%s item_count=%d sparse_feature_count=%d", path, len(store.item_ids), len(store.feature_ids))
    return store


def save_item_sparse_feature_store_cache(
    cache_path: str | Path,
    store: ItemSparseFeatureStore,
    *,
    metadata: dict[str, Any],
) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": dict(metadata),
        "store_metadata": dict(store.metadata),
        "feature_ids": tuple(store.feature_ids),
        "item_ids": torch.from_numpy(np.asarray(store.item_ids, dtype=np.int64)),
        "feature_matrix": torch.from_numpy(np.asarray(store.feature_matrix, dtype=np.int32)),
        "has_item_feat": torch.from_numpy(np.asarray(store.has_item_feat, dtype=np.bool_)),
    }
    torch.save(payload, path)
    LOGGER.info("Item sparse feature cache saved: path=%s bytes=%d", path, path.stat().st_size)


def load_dense_embedding_store_cache(
    cache_path: str | Path,
    *,
    expected_metadata: dict[str, Any],
) -> DenseEmbeddingStore | None:
    path = Path(cache_path)
    if not path.exists():
        return None
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or not _metadata_matches(payload, expected_metadata):
        LOGGER.info("Dense embedding cache stale: path=%s", path)
        return None
    embeddings = payload["embeddings"].detach().cpu().to(dtype=torch.float32).numpy()
    store = DenseEmbeddingStore(
        item_ids=payload["item_ids"].detach().cpu().numpy().astype(np.int64, copy=False),
        embeddings=embeddings,
        metadata=dict(payload.get("store_metadata", {})),
    )
    LOGGER.info("Dense embedding cache hit: path=%s item_count=%d embedding_dim=%d", path, len(store.item_ids), store.embedding_dim)
    return store


def save_dense_embedding_store_cache(
    cache_path: str | Path,
    store: DenseEmbeddingStore,
    *,
    metadata: dict[str, Any],
    dtype: str = "float16",
) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    embedding_dtype = torch.float16 if str(dtype).lower() == "float16" else torch.float32
    payload = {
        "metadata": dict(metadata),
        "store_metadata": dict(store.metadata),
        "item_ids": torch.from_numpy(np.asarray(store.item_ids, dtype=np.int64)),
        "embeddings": torch.from_numpy(np.asarray(store.embeddings)).to(dtype=embedding_dtype),
    }
    torch.save(payload, path)
    LOGGER.info("Dense embedding cache saved: path=%s bytes=%d dtype=%s", path, path.stat().st_size, str(dtype))

def _safe_int(value: Any) -> int | None:
    return safe_int(value)


def load_indexer(indexer_path: str | Path) -> dict[str, Any]:
    LOGGER.info("Loading indexer: %s", indexer_path)
    started_at = time.perf_counter()
    with Path(indexer_path).open("rb") as handle:
        indexer = pickle.load(handle)
    LOGGER.info("Indexer loaded: elapsed=%.2fs", time.perf_counter() - started_at)
    return indexer


def load_indexer_item_map(indexer_path: str | Path) -> dict[str, int]:
    indexer = load_indexer(indexer_path)
    item_map = {str(key): int(value) for key, value in indexer["i"].items()}
    LOGGER.info("Indexer item map ready: item_count=%d", len(item_map))
    return item_map


def load_indexer_feature_maps(
    indexer_path: str | Path,
    feature_ids: tuple[str, ...],
) -> dict[str, dict[Any, Any]]:
    indexer = load_indexer(indexer_path)
    feature_root = indexer.get("f", {})
    return {
        str(feature_id): dict(feature_root.get(str(feature_id), {}))
        for feature_id in feature_ids
    }


def feature_vocab_sizes(
    feature_indexers: dict[str, dict[Any, Any]],
    feature_ids: tuple[str, ...],
) -> tuple[int, ...]:
    output: list[int] = []
    for feature_id in feature_ids:
        mapping = feature_indexers.get(str(feature_id), {})
        if not mapping:
            output.append(0)
            continue
        try:
            output.append(int(max(int(value) for value in mapping.values())))
        except Exception:
            output.append(int(len(mapping)))
    return tuple(output)


def _lookup_indexer_feature_id(indexer_feature_map: dict[Any, Any], raw_value: Any) -> int | None:
    if raw_value in indexer_feature_map:
        return int(indexer_feature_map[raw_value])
    try:
        value_as_int = int(raw_value)
        if value_as_int in indexer_feature_map:
            return int(indexer_feature_map[value_as_int])
    except Exception:
        pass
    value_as_str = str(raw_value)
    if value_as_str in indexer_feature_map:
        return int(indexer_feature_map[value_as_str])
    return None


def parse_indexed_feature_value(
    value: Any,
    *,
    indexer_feature_map: dict[Any, Any],
    feature_vocab_size: int,
) -> int:
    if value is None:
        return 0
    raw_value = value
    if isinstance(value, dict):
        cold_start = value.get("cold_start")
        cold_start_value = _safe_int(cold_start)
        if cold_start_value is not None and cold_start_value != 0:
            return 0
        flag = value.get("is_str")
        flag_value = _safe_int(flag)
        if flag_value is not None and flag_value != 0:
            return 0
        raw_value = value.get("feature_value")
        if raw_value is None:
            raw_value = value.get("value")
        if raw_value is None:
            return 0

    mapped_value = _lookup_indexer_feature_id(indexer_feature_map, raw_value)
    if mapped_value is not None:
        parsed = mapped_value
    else:
        parsed = _safe_int(raw_value)
        if parsed is None:
            return 0

    if parsed < 0 or parsed > int(feature_vocab_size):
        return 0
    return int(parsed)


def _build_numeric_oid_lookup(
    indexer_item_map: dict[str, int],
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    try:
        oid_values = np.fromiter((int(key) for key in indexer_item_map.keys()), dtype=np.int64, count=len(indexer_item_map))
        item_values = np.fromiter(indexer_item_map.values(), dtype=np.int64, count=len(indexer_item_map))
        sort_order = np.argsort(oid_values)
        return oid_values[sort_order], item_values[sort_order]
    except Exception:
        return None, None


def _map_batch_oids_to_item_ids(
    batch_oids: np.ndarray,
    *,
    indexer_item_map: dict[str, int],
    lookup_sorted_oids: np.ndarray | None,
    lookup_sorted_item_ids: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if lookup_sorted_oids is not None and lookup_sorted_item_ids is not None:
        try:
            oid_int = batch_oids.astype(np.int64, copy=False)
            positions = np.searchsorted(lookup_sorted_oids, oid_int)
            in_range = positions < len(lookup_sorted_oids)
            valid_mask = np.zeros(len(batch_oids), dtype=np.bool_)
            if bool(in_range.any()):
                valid_rows = np.nonzero(in_range)[0]
                matched = lookup_sorted_oids[positions[valid_rows]] == oid_int[valid_rows]
                valid_mask[valid_rows] = matched
            batch_ids = np.full(len(batch_oids), -1, dtype=np.int64)
            if bool(valid_mask.any()):
                batch_ids[valid_mask] = lookup_sorted_item_ids[positions[valid_mask]]
            return batch_ids, valid_mask
        except Exception:
            pass

    batch_ids = np.fromiter(
        (indexer_item_map.get(str(oid), -1) if oid is not None else -1 for oid in batch_oids),
        dtype=np.int64,
        count=len(batch_oids),
    )
    return batch_ids, batch_ids >= 0


def iter_mm_embedding_batches(
    mm_emb_path: str | Path,
    indexer_item_map: dict[str, int],
    *,
    batch_size: int = 200_000,
    log_every_batches: int = 20,
) -> Iterator[MmEmbeddingBatch]:
    if batch_size <= 0:
        raise ValueError(f"mm embedding batch_size must be > 0, got {batch_size}")
    LOGGER.info("Scanning mm embeddings: path=%s", mm_emb_path)
    dataset = ds.dataset(str(mm_emb_path), format="parquet")
    batch_readahead = 16
    fragment_readahead = 4
    scanner = dataset.scanner(
        columns=["anonymous_cid", "emb"],
        batch_size=int(batch_size),
        batch_readahead=int(batch_readahead),
        fragment_readahead=int(fragment_readahead),
        use_threads=True,
    )
    LOGGER.info(
        (
            "mm scanner ready: batch_size=%d batch_readahead=%d fragment_readahead=%d "
            "use_threads=%s fragments=%d"
        ),
        int(batch_size),
        int(batch_readahead),
        int(fragment_readahead),
        True,
        len(dataset.files),
    )

    lookup_sorted_oids, lookup_sorted_item_ids = _build_numeric_oid_lookup(indexer_item_map)
    if lookup_sorted_oids is not None and lookup_sorted_item_ids is not None:
        LOGGER.info("Built numeric OID lookup for fast searchsorted mapping.")
    else:
        LOGGER.info("Falling back to dict lookup for OID mapping.")

    scanned_rows = 0
    matched_rows = 0
    scan_started_at = time.perf_counter()
    for batch_index, record_batch in enumerate(scanner.to_batches(), start=1):
        anonymous_cid_array = record_batch.column(0)
        emb_array = record_batch.column(1)
        batch_oids = anonymous_cid_array.to_numpy(zero_copy_only=False)
        scanned_rows += int(len(batch_oids))

        batch_ids, valid_mask = _map_batch_oids_to_item_ids(
            batch_oids,
            indexer_item_map=indexer_item_map,
            lookup_sorted_oids=lookup_sorted_oids,
            lookup_sorted_item_ids=lookup_sorted_item_ids,
        )
        if not bool(valid_mask.any()):
            continue

        if emb_array.null_count == 0 and record_batch.num_rows > 0:
            flattened = pc.list_flatten(emb_array)
            flat_values = flattened.to_numpy(zero_copy_only=False)
            if flat_values.size % record_batch.num_rows != 0:
                raise ValueError(
                    f"Unexpected flattened embedding size from {mm_emb_path}: "
                    f"size={flat_values.size}, rows={record_batch.num_rows}"
                )
            emb_dim = flat_values.size // record_batch.num_rows
            batch_embeddings = np.asarray(flat_values, dtype=np.float32).reshape(record_batch.num_rows, emb_dim)
            output_item_ids = batch_ids[valid_mask]
            output_embeddings = batch_embeddings[valid_mask]
            matched_rows += int(valid_mask.sum())
        else:
            batch = record_batch.to_pydict()
            fallback_ids: list[int] = []
            fallback_embeddings: list[np.ndarray] = []
            for item_id, embedding in zip(batch_ids.tolist(), batch["emb"]):
                if item_id < 0 or embedding is None:
                    continue
                fallback_ids.append(int(item_id))
                fallback_embeddings.append(np.asarray(embedding, dtype=np.float32))
            if not fallback_embeddings:
                continue
            output_item_ids = np.asarray(fallback_ids, dtype=np.int64)
            output_embeddings = np.stack(fallback_embeddings, axis=0)
            matched_rows += int(len(fallback_ids))

        if batch_index == 1 or (log_every_batches > 0 and batch_index % log_every_batches == 0):
            elapsed = max(time.perf_counter() - scan_started_at, 1e-6)
            LOGGER.info(
                (
                    "mm scan progress: batch=%d scanned_rows=%d matched_rows=%d "
                    "elapsed=%.2fs scanned_rows_per_sec=%.0f matched_rows_per_sec=%.0f"
                ),
                batch_index,
                scanned_rows,
                matched_rows,
                elapsed,
                scanned_rows / elapsed,
                matched_rows / elapsed,
            )

        yield MmEmbeddingBatch(item_ids=output_item_ids, embeddings=output_embeddings)

    total_elapsed = time.perf_counter() - scan_started_at
    LOGGER.info(
        "mm scan finished: scanned_rows=%d matched_rows=%d elapsed=%.2fs",
        scanned_rows,
        matched_rows,
        total_elapsed,
    )


def load_mm_embeddings_with_item_ids(
    mm_emb_path: str | Path,
    indexer_item_map: dict[str, int],
    *,
    batch_size: int = 200_000,
    log_every_batches: int = 20,
) -> tuple[list[int], torch.Tensor]:
    item_id_chunks: list[np.ndarray] = []
    embedding_chunks: list[np.ndarray] = []
    concat_started_at = time.perf_counter()
    for batch in iter_mm_embedding_batches(
        mm_emb_path=mm_emb_path,
        indexer_item_map=indexer_item_map,
        batch_size=int(batch_size),
        log_every_batches=int(log_every_batches),
    ):
        item_id_chunks.append(batch.item_ids)
        embedding_chunks.append(batch.embeddings)
    if not embedding_chunks:
        raise ValueError(
            f"No usable multimodal embeddings found under {mm_emb_path}. "
            "Check mm_emb path and indexer overlap."
        )
    item_ids_array = np.concatenate(item_id_chunks, axis=0)
    embedding_array = np.concatenate(embedding_chunks, axis=0)
    LOGGER.info(
        "mm embedding concat finished: item_count=%d emb_dim=%d concat_elapsed=%.2fs",
        int(item_ids_array.shape[0]),
        int(embedding_array.shape[1]),
        time.perf_counter() - concat_started_at,
    )
    return item_ids_array.tolist(), torch.from_numpy(embedding_array)


def load_mm_embedding_store(
    mm_emb_path: str | Path,
    indexer_item_map: dict[str, int],
    *,
    batch_size: int = 200_000,
    log_every_batches: int = 20,
    source_name: str = "mm_emb",
) -> DenseEmbeddingStore:
    item_ids, embedding_tensor = load_mm_embeddings_with_item_ids(
        mm_emb_path=mm_emb_path,
        indexer_item_map=indexer_item_map,
        batch_size=int(batch_size),
        log_every_batches=int(log_every_batches),
    )
    item_ids_array = np.asarray(item_ids, dtype=np.int64)
    embeddings = embedding_tensor.detach().cpu().numpy().astype(np.float32, copy=False)
    sort_order = np.argsort(item_ids_array, kind="mergesort")
    item_ids_array = item_ids_array[sort_order]
    embeddings = embeddings[sort_order]
    metadata: dict[str, float | int | str | bool] = {
        "source_name": str(source_name),
        "item_count": int(item_ids_array.shape[0]),
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
    }
    LOGGER.info(
        "Dense embedding store ready: source=%s item_count=%d embedding_dim=%d",
        str(source_name),
        int(metadata["item_count"]),
        int(metadata["embedding_dim"]),
    )
    return DenseEmbeddingStore(
        item_ids=item_ids_array,
        embeddings=embeddings,
        metadata=metadata,
    )


def load_item_sparse_feature_store(
    item_feat_path: str | Path,
    item_ids: list[int] | np.ndarray,
    *,
    feature_ids: tuple[str, ...],
    feature_indexers: dict[str, dict[Any, Any]],
    batch_size: int = 200_000,
    log_every_batches: int = 20,
) -> ItemSparseFeatureStore:
    if batch_size <= 0:
        raise ValueError(f"item feature batch_size must be > 0, got {batch_size}")
    dataset = ds.dataset(str(item_feat_path), format="parquet")
    schema_columns = {field.name for field in dataset.schema}
    required_columns = ["item_id", *feature_ids]
    missing_columns = [column for column in required_columns if column not in schema_columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in {item_feat_path}: {missing_columns}")

    requested_item_ids = np.asarray(item_ids, dtype=np.int64)
    sorted_item_ids = np.sort(requested_item_ids)
    feature_matrix = np.zeros((len(sorted_item_ids), len(feature_ids)), dtype=np.int64)
    matched_mask = np.zeros(len(sorted_item_ids), dtype=np.bool_)
    vocab_sizes = {
        feature_id: (
            int(max(int(value) for value in feature_indexers.get(feature_id, {}).values()))
            if feature_indexers.get(feature_id)
            else 0
        )
        for feature_id in feature_ids
    }

    LOGGER.info(
        "Scanning item sparse features: path=%s sparse_feature_count=%d batch_size=%d",
        item_feat_path,
        len(feature_ids),
        int(batch_size),
    )
    scanner = dataset.scanner(columns=required_columns, batch_size=int(batch_size), use_threads=True)
    scanned_rows = 0
    matched_rows = 0
    for batch_index, record_batch in enumerate(scanner.to_batches(), start=1):
        batch = record_batch.to_pydict()
        scanned_rows += int(len(batch["item_id"]))
        raw_ids = np.fromiter(
            (int(value) if value is not None else -1 for value in batch["item_id"]),
            dtype=np.int64,
            count=len(batch["item_id"]),
        )
        positions = np.searchsorted(sorted_item_ids, raw_ids)
        valid = (raw_ids >= 0) & (positions < len(sorted_item_ids))
        if not bool(valid.any()):
            continue
        candidate_rows = np.nonzero(valid)[0]
        candidate_positions = positions[candidate_rows]
        equal_mask = sorted_item_ids[candidate_positions] == raw_ids[candidate_rows]
        if not bool(equal_mask.any()):
            continue

        source_rows = candidate_rows[equal_mask]
        target_rows = candidate_positions[equal_mask]
        matched_mask[target_rows] = True
        matched_rows += int(len(target_rows))

        for feature_idx, feature_id in enumerate(feature_ids):
            values = batch.get(feature_id)
            if values is None:
                continue
            parsed = np.fromiter(
                (
                    parse_indexed_feature_value(
                        value,
                        indexer_feature_map=feature_indexers.get(feature_id, {}),
                        feature_vocab_size=vocab_sizes[feature_id],
                    )
                    for value in values
                ),
                dtype=np.int64,
                count=len(values),
            )
            feature_matrix[target_rows, feature_idx] = parsed[source_rows]

        if batch_index == 1 or (log_every_batches > 0 and batch_index % log_every_batches == 0):
            LOGGER.info(
                "item feature scan progress: batch=%d scanned_rows=%d matched_rows=%d",
                batch_index,
                scanned_rows,
                matched_rows,
            )

    has_item_feat = (feature_matrix > 0).any(axis=1)
    LOGGER.info(
        "item feature scan finished: scanned_rows=%d matched_rows=%d",
        scanned_rows,
        matched_rows,
    )
    metadata: dict[str, float | int] = {
        "item_count": int(len(sorted_item_ids)),
        "feature_dim": int(len(feature_ids)),
        "matched_item_count": int(matched_mask.sum()),
        "matched_item_ratio": float(matched_mask.mean()) if len(matched_mask) > 0 else 0.0,
        "has_item_feat_count": int(has_item_feat.sum()),
        "has_item_feat_ratio": float(has_item_feat.mean()) if len(has_item_feat) > 0 else 0.0,
        "nonzero_value_ratio": float((feature_matrix > 0).mean()) if feature_matrix.size > 0 else 0.0,
    }
    return ItemSparseFeatureStore(
        item_ids=sorted_item_ids,
        feature_ids=tuple(str(feature_id) for feature_id in feature_ids),
        feature_matrix=feature_matrix,
        has_item_feat=has_item_feat,
        metadata=metadata,
    )


def load_precomputed_embedding_parquet(
    embedding_path: str | Path,
) -> tuple[list[int], torch.Tensor, dict[str, float | int | str | bool]]:
    started_at = time.perf_counter()
    dataset = ds.dataset(str(embedding_path), format="parquet")
    schema_columns = set(dataset.schema.names)
    required_columns = {"item_id", "emb"}
    missing_columns = sorted(required_columns - schema_columns)
    if missing_columns:
        raise ValueError(f"Missing required columns in {embedding_path}: {missing_columns}")

    item_id_chunks: list[np.ndarray] = []
    embedding_chunks: list[np.ndarray] = []
    scanner = dataset.scanner(columns=["item_id", "emb"], batch_size=200_000, use_threads=True)
    scanned_rows = 0
    for batch_index, record_batch in enumerate(scanner.to_batches(), start=1):
        item_ids = record_batch.column(0).to_numpy(zero_copy_only=False)
        emb_array = record_batch.column(1)
        scanned_rows += int(len(item_ids))
        if len(item_ids) == 0:
            continue
        if emb_array.null_count == 0 and record_batch.num_rows > 0:
            flattened = pc.list_flatten(emb_array)
            flat_values = flattened.to_numpy(zero_copy_only=False)
            if flat_values.size % record_batch.num_rows != 0:
                raise ValueError(
                    f"Unexpected flattened embedding size from {embedding_path}: "
                    f"size={flat_values.size}, rows={record_batch.num_rows}"
                )
            emb_dim = flat_values.size // record_batch.num_rows
            batch_embeddings = np.asarray(flat_values, dtype=np.float32).reshape(record_batch.num_rows, emb_dim)
        else:
            data = record_batch.to_pydict()
            valid_rows = [row_idx for row_idx, embedding in enumerate(data["emb"]) if embedding is not None]
            if not valid_rows:
                continue
            batch_embeddings = np.stack(
                [np.asarray(data["emb"][row_idx], dtype=np.float32) for row_idx in valid_rows],
                axis=0,
            )
            item_ids = np.asarray([item_ids[row_idx] for row_idx in valid_rows], dtype=np.int64)
        batch_item_ids = np.fromiter((int(value) for value in item_ids), dtype=np.int64, count=len(item_ids))
        item_id_chunks.append(batch_item_ids)
        embedding_chunks.append(batch_embeddings)
        if batch_index == 1 or batch_index % 20 == 0:
            LOGGER.info(
                "precomputed embedding scan progress: batch=%d scanned_rows=%d",
                batch_index,
                scanned_rows,
            )

    if not embedding_chunks:
        raise ValueError(f"No embeddings found under {embedding_path}")
    item_ids_array = np.concatenate(item_id_chunks, axis=0)
    embedding_array = np.concatenate(embedding_chunks, axis=0)
    metadata: dict[str, float | int | str | bool] = {
        "item_count": int(item_ids_array.shape[0]),
        "embedding_dim": int(embedding_array.shape[1]),
        "embedding_preprocessing": "precomputed_parquet",
        "load_elapsed_sec": float(time.perf_counter() - started_at),
    }
    LOGGER.info(
        "Precomputed embeddings ready: item_count=%d dim=%d elapsed=%.2fs",
        int(item_ids_array.shape[0]),
        int(embedding_array.shape[1]),
        time.perf_counter() - started_at,
    )
    return item_ids_array.tolist(), torch.from_numpy(embedding_array), metadata


def preprocess_input_embeddings(
    embeddings: torch.Tensor,
    *,
    l2_normalize: bool = False,
) -> tuple[torch.Tensor, dict[str, float | int | str | bool]]:
    processed = embeddings.to(dtype=torch.float32)
    metadata: dict[str, float | int | str | bool] = {
        "embedding_preprocessing": "none",
        "l2_normalize": bool(l2_normalize),
    }
    if l2_normalize:
        processed = F.normalize(processed, p=2.0, dim=-1, eps=1e-12)
        metadata["embedding_preprocessing"] = "l2_normalize"
    return processed, metadata
