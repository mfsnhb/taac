from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds
import torch
from tqdm import tqdm


ITEM_FEATURE_IDS = ["100", "101", "102", "112", "114", "115", "116", "117", "118", "119", "120", "121", "122"]
EMB_SHAPE_DICT = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}


def _lookup_indexer_item_id(indexer_item_map: dict[Any, Any], raw_item_id: Any) -> int:
    if raw_item_id in indexer_item_map:
        return int(indexer_item_map[raw_item_id])
    try:
        item_as_int = int(raw_item_id)
        if item_as_int in indexer_item_map:
            return int(indexer_item_map[item_as_int])
    except Exception:
        pass
    item_as_str = str(raw_item_id)
    if item_as_str in indexer_item_map:
        return int(indexer_item_map[item_as_str])
    return 0


def _lookup_mm_embedding(mm_feature_map: dict[Any, Any], raw_item_id: Any, emb_dim: int) -> np.ndarray:
    candidates: list[Any] = [raw_item_id, str(raw_item_id)]
    try:
        candidates.insert(1, int(raw_item_id))
    except Exception:
        pass
    for candidate in candidates:
        if candidate in mm_feature_map:
            return mm_feature_map[candidate]
    return np.zeros(emb_dim, dtype=np.float32)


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


def _candidate_id_column(dataset: ds.Dataset) -> str:
    names = set(dataset.schema.names)
    if "creative_id" in names:
        return "creative_id"
    if "item_id" in names:
        return "item_id"
    raise ValueError(f"Unsupported candidate schema, missing item id column in {names}")


def _parse_feature_value(
    value: Any,
    indexer_feature_map: dict[Any, Any],
    feature_vocab_size: int,
) -> int:
    if value is None:
        return 0
    raw_value = value
    if isinstance(value, dict):
        cold_start = value.get("cold_start")
        if cold_start is not None and int(cold_start) != 0:
            return 0
        flag = value.get("is_str")
        if flag is not None and int(flag) != 0:
            return 0
        raw_value = value.get("feature_value")
        if raw_value is None:
            return 0

    mapped_value = _lookup_indexer_feature_id(indexer_feature_map, raw_value)
    if mapped_value is not None:
        parsed = mapped_value
    else:
        try:
            parsed = int(raw_value)
        except Exception:
            return 0

    if parsed < 0 or parsed > feature_vocab_size:
        return 0
    return parsed


def _feature_vocab_size(indexer_feature_map: dict[Any, Any]) -> int:
    if not indexer_feature_map:
        return 0
    try:
        return int(max(int(value) for value in indexer_feature_map.values()))
    except Exception:
        return len(indexer_feature_map)


def _encode_candidate_batches(
    candidate_item_ids: list[int],
    candidate_features: list[dict[str, Any]],
    model: torch.nn.Module,
    device: str,
    batch_size: int,
    use_fp16: bool,
) -> torch.Tensor:
    embedding_dtype = torch.float16 if use_fp16 else torch.float32
    use_autocast = bool(use_fp16 and str(device).startswith("cuda"))
    all_embs: list[torch.Tensor] = []

    for start in range(0, len(candidate_item_ids), int(batch_size)):
        end = min(start + int(batch_size), len(candidate_item_ids))
        item_seq = torch.tensor(candidate_item_ids[start:end], device=device).unsqueeze(0)
        batch_feat = np.array(candidate_features[start:end], dtype=object)
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16) if use_autocast else nullcontext()
        )
        with autocast_context:
            batch_emb = model.feat2emb(item_seq, [batch_feat], include_user=False).squeeze(0)
        all_embs.append(batch_emb.detach().cpu().to(dtype=embedding_dtype))

    if not all_embs:
        raise ValueError("No candidate embeddings were produced after batch encoding.")
    return torch.cat(all_embs, dim=0)


def build_candidate_embeddings(
    helper: Any,
    model: torch.nn.Module,
    candidate_path: str | Path | None,
    device: str,
    candidate_source: str = "official_candidate",
    batch_size: int = 4096,
    scanner_batch_size: int = 100_000,
    use_fp16: bool = False,
) -> tuple[list[int], torch.Tensor]:
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if int(scanner_batch_size) <= 0:
        raise ValueError(f"scanner_batch_size must be > 0, got {scanner_batch_size}")

    item_indexer = helper.indexer["i"]
    feature_indexers = {feature_id: helper.indexer["f"].get(feature_id, {}) for feature_id in ITEM_FEATURE_IDS}
    feature_vocab_sizes = {
        feature_id: _feature_vocab_size(feature_indexers[feature_id]) for feature_id in ITEM_FEATURE_IDS
    }
    item_emb_feature_ids = list(helper.feature_types["item_emb"])
    mm_emb_maps = {feature_id: helper.mm_emb_dict[feature_id] for feature_id in item_emb_feature_ids}
    model.eval()

    if candidate_source == "all_items":
        candidate_feature_by_item: dict[int, dict[str, Any]] = {}
        for raw_item_id, raw_feature_map in helper.item_feat_dict.items():
            item_rid = _lookup_indexer_item_id(item_indexer, raw_item_id)
            if int(item_rid) <= 0:
                continue
            candidate_feature_by_item[int(item_rid)] = helper.fill_missing_feat(raw_feature_map, item_rid)

        if not candidate_feature_by_item:
            raise ValueError("No dataset item candidates were found in helper.item_feat_dict.")

        sorted_candidates = sorted(candidate_feature_by_item.items(), key=lambda item: item[0])
        candidate_item_ids = [item_id for item_id, _ in sorted_candidates]
        candidate_features = [feature_map for _, feature_map in sorted_candidates]
        embeddings = _encode_candidate_batches(
            candidate_item_ids=candidate_item_ids,
            candidate_features=candidate_features,
            model=model,
            device=device,
            batch_size=int(batch_size),
            use_fp16=use_fp16,
        )
        return candidate_item_ids, embeddings

    if candidate_source != "official_candidate":
        raise ValueError(f"Unsupported candidate_source: {candidate_source}")
    if candidate_path is None:
        raise ValueError("candidate_path must be provided when candidate_source='official_candidate'.")

    dataset = ds.dataset(str(candidate_path), format="parquet")
    item_id_column = _candidate_id_column(dataset)
    columns = [item_id_column, *ITEM_FEATURE_IDS]
    scanner = dataset.scanner(columns=columns, batch_size=int(scanner_batch_size))
    scanner_total = (dataset.count_rows() + int(scanner_batch_size) - 1) // int(scanner_batch_size)

    candidate_item_ids: list[int] = []
    all_embs: list[torch.Tensor] = []

    for batch in tqdm(scanner.to_batches(), total=scanner_total, desc="Parsing candidate"):
        batch_dict = batch.to_pydict()
        item_ids = batch_dict[item_id_column]
        feature_columns = {feature_id: batch_dict.get(feature_id) for feature_id in ITEM_FEATURE_IDS}

        batch_item_ids: list[int] = []
        batch_features: list[dict[str, Any]] = []
        for row_index, raw_item_id in enumerate(item_ids):
            if raw_item_id is None:
                continue
            item_rid = _lookup_indexer_item_id(item_indexer, raw_item_id)
            if int(item_rid) <= 0:
                continue

            feature_map: dict[str, Any] = {}
            for feature_id in ITEM_FEATURE_IDS:
                values = feature_columns[feature_id]
                feature_map[feature_id] = (
                    _parse_feature_value(
                        values[row_index],
                        indexer_feature_map=feature_indexers[feature_id],
                        feature_vocab_size=feature_vocab_sizes[feature_id],
                    )
                    if values
                    else 0
                )
            for feature_id in item_emb_feature_ids:
                feature_map[feature_id] = _lookup_mm_embedding(
                    mm_emb_maps[feature_id],
                    raw_item_id,
                    emb_dim=EMB_SHAPE_DICT[feature_id],
                )

            batch_item_ids.append(int(item_rid))
            batch_features.append(helper.fill_missing_feat(feature_map, item_rid))

        if not batch_item_ids:
            continue

        all_embs.append(
            _encode_candidate_batches(
                candidate_item_ids=batch_item_ids,
                candidate_features=batch_features,
                model=model,
                device=device,
                batch_size=int(batch_size),
                use_fp16=use_fp16,
            )
        )
        candidate_item_ids.extend(batch_item_ids)

    if not all_embs:
        raise ValueError(
            f"No candidate embeddings were built from {candidate_path}; check candidate item_id format and indexer mapping."
        )

    return candidate_item_ids, torch.cat(all_embs, dim=0)
