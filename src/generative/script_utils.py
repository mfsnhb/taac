from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from src.generative.dataset import GSTTargetLogQ, SidTokenLayout, UserFeatureStore, resolve_sequence_and_token_lengths
from src.generative.item_tower import FINALIST_ITEM_FEATURE_IDS, ItemFeatureLookup, TrainableItemTower
from src.generative.model import GenerativeSequentialTransducer, EncoderDecoderSidModel
from src.item_fusion.io import (
    feature_vocab_sizes,
    load_indexer_feature_maps,
    load_indexer_item_map,
    load_item_sparse_feature_store,
    load_mm_embedding_store,
)

@dataclass(frozen=True, slots=True)
class SidRuntime:
    item_to_sid: dict[int, tuple[int, ...]]
    unknown_sid: tuple[int, ...] | None
    unknown_sid_item_count: int
    sid_vocab_sizes: list[int]
    token_layout: SidTokenLayout

def load_item_to_sid(path: str | Path) -> dict[int, tuple[int, ...]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    data = table.to_pydict()
    sid_columns = sorted(
        (column for column in table.column_names if re.fullmatch(r"sid_\d+", column)),
        key=lambda name: int(name.split("_", maxsplit=1)[1]),
    )
    if not sid_columns:
        raise ValueError(f"No sid_* columns found in {path}")
    item_ids = data["item_id"]
    sid_values_by_level = [data[column] for column in sid_columns]
    return {
        int(item_id): tuple(int(level_values[row_idx]) for level_values in sid_values_by_level)
        for row_idx, item_id in enumerate(item_ids)
    }


def load_matching_state_dict_by_shape(
    *,
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    device: torch.device | str,
    logger: logging.Logger | None = None,
) -> tuple[int, int]:
    checkpoint = torch.load(checkpoint_path, map_location=torch.device(device))
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid checkpoint payload: {checkpoint_path}")
    model_state = model.state_dict()
    matched_state = {}
    skipped_count = 0
    for name, value in checkpoint.items():
        if name not in model_state or tuple(model_state[name].shape) != tuple(value.shape):
            skipped_count += 1
            continue
        matched_state[name] = value
    model.load_state_dict(matched_state, strict=False)
    if logger is not None:
        logger.info(
            "Checkpoint loaded by shape: path=%s loaded=%d skipped=%d",
            checkpoint_path,
            len(matched_state),
            skipped_count,
        )
    return len(matched_state), skipped_count


def resolve_logq_cache_path(path: str | Path | None, *, default_filename: str = "target_logq.pt") -> Path | None:
    if path is None or str(path).strip() == "":
        return None
    resolved = Path(path).expanduser().resolve()
    if resolved.exists() and resolved.is_dir():
        return resolved / str(default_filename)
    if resolved.suffix == "":
        return resolved / str(default_filename)
    return resolved


TARGET_LOGQ_CACHE_SCOPE = "next_item_powered"


def load_target_logq_cache(cache_path: Path, *, sampling_power: float) -> GSTTargetLogQ:
    payload = torch.load(cache_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid LogQ cache payload: {cache_path}")
    if payload.get("target_scope") != TARGET_LOGQ_CACHE_SCOPE:
        raise ValueError(f"Stale LogQ cache target_scope in {cache_path}")
    if abs(float(payload.get("sampling_power", -1.0)) - float(sampling_power)) > 1e-12:
        raise ValueError(f"Stale LogQ cache sampling_power in {cache_path}")
    item_logq = payload.get("item_logq")
    sampling_item_ids = payload.get("sampling_item_ids")
    sampling_probs = payload.get("sampling_probs")
    if not isinstance(item_logq, torch.Tensor):
        raise ValueError(f"LogQ cache missing item_logq tensor: {cache_path}")
    if not isinstance(sampling_item_ids, torch.Tensor) or not isinstance(sampling_probs, torch.Tensor):
        raise ValueError(f"LogQ cache missing sampling distribution tensors: {cache_path}")
    return GSTTargetLogQ(
        item_logq=item_logq.detach().cpu().to(dtype=torch.float32).contiguous(),
        min_logq=float(payload["min_logq"]),
        supervised_position_count=int(payload["supervised_position_count"]),
        unique_item_count=int(payload["unique_item_count"]),
        sampling_item_ids=sampling_item_ids.detach().cpu().to(dtype=torch.long).contiguous(),
        sampling_probs=sampling_probs.detach().cpu().to(dtype=torch.float32).contiguous(),
        sampling_power=float(payload["sampling_power"]),
    )


def save_target_logq_cache(
    cache_path: Path,
    target_logq: GSTTargetLogQ,
    *,
    seq_path: Path,
    max_len: int,
    item_sid_path: Path | None = None,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "item_logq": target_logq.item_logq.detach().cpu().to(dtype=torch.float32).contiguous(),
        "min_logq": float(target_logq.min_logq),
        "supervised_position_count": int(target_logq.supervised_position_count),
        "unique_item_count": int(target_logq.unique_item_count),
        "sampling_item_ids": target_logq.sampling_item_ids.detach().cpu().to(dtype=torch.long).contiguous(),
        "sampling_probs": target_logq.sampling_probs.detach().cpu().to(dtype=torch.float32).contiguous(),
        "sampling_power": float(target_logq.sampling_power),
        "seq_path": str(seq_path),
        "max_len": int(max_len),
        "target_scope": TARGET_LOGQ_CACHE_SCOPE,
    }
    if item_sid_path is not None:
        payload["item_sid_path"] = str(item_sid_path)
    torch.save(payload, cache_path)


def infer_sid_vocab_sizes(item_to_sid: dict[int, tuple[int, ...]]) -> list[int]:
    first_sid = next(iter(item_to_sid.values()), None)
    if first_sid is None:
        raise ValueError("item_to_sid is empty.")
    max_values = [0] * len(first_sid)
    for sid_tuple in item_to_sid.values():
        if len(sid_tuple) != len(max_values):
            raise ValueError("Inconsistent SID level count in item_to_sid.")
        for sid_idx, sid_value in enumerate(sid_tuple):
            if sid_value > max_values[sid_idx]:
                max_values[sid_idx] = sid_value
    return [value + 2 for value in max_values]


def summarize_unknown_sid_items(
    item_to_sid: dict[int, tuple[int, ...]],
) -> tuple[tuple[int, ...] | None, int]:
    unknown_sid = item_to_sid.get(0)
    if unknown_sid is None:
        return None, 0
    unknown_item_count = sum(
        1
        for item_id, sid_tuple in item_to_sid.items()
        if int(item_id) != 0 and tuple(int(value) for value in sid_tuple) == tuple(int(value) for value in unknown_sid)
    )
    return tuple(int(value) for value in unknown_sid), int(unknown_item_count)


def load_sid_runtime(path: str | Path, action_vocab_size: int) -> SidRuntime:
    item_to_sid = load_item_to_sid(path)
    unknown_sid, unknown_sid_item_count = summarize_unknown_sid_items(item_to_sid)
    sid_vocab_sizes = infer_sid_vocab_sizes(item_to_sid)
    token_layout = SidTokenLayout(sid_vocab_sizes=sid_vocab_sizes, action_vocab_size=int(action_vocab_size))
    return SidRuntime(
        item_to_sid=item_to_sid,
        unknown_sid=unknown_sid,
        unknown_sid_item_count=int(unknown_sid_item_count),
        sid_vocab_sizes=sid_vocab_sizes,
        token_layout=token_layout,
    )


def resolve_generative_lengths(
    *,
    architecture: str,
    token_layout: SidTokenLayout,
    config: Mapping[str, object],
) -> tuple[int, int]:
    if str(architecture).strip().lower() == "encoder_decoder":
        return resolve_sequence_and_token_lengths(
            token_layout=token_layout,
            max_len=config.get("max_len"),
            max_seq_len=config.get("max_seq_len"),
        )
    max_len = max(1, int(config.get("max_len", 100)))
    return max_len, int(max_len) + 1


def _as_string_tuple(values: object, default: tuple[str, ...]) -> tuple[str, ...]:
    if values is None:
        return default
    if isinstance(values, str):
        return tuple(part.strip() for part in values.split(",") if part.strip())
    return tuple(str(value) for value in values)  # type: ignore[operator]


def _parse_cross_feature_pairs(values: object) -> tuple[tuple[str, str], ...]:
    if values is None:
        return ()
    pairs: list[tuple[str, str]] = []
    for value in values:  # type: ignore[operator]
        if isinstance(value, str):
            parts = [part.strip() for part in value.replace("+", ":").split(":") if part.strip()]
        else:
            parts = [str(part) for part in value]  # type: ignore[operator]
        if len(parts) != 2:
            raise ValueError(f"Invalid retrieval cross feature pair: {value!r}")
        pairs.append((parts[0], parts[1]))
    return tuple(pairs)


def resolve_user_feature_store_from_config(
    *,
    config: Mapping[str, object],
    user_feat_arg_path: str | Path | None,
    scanner_batch_size: int,
) -> tuple[UserFeatureStore, str | None]:
    user_sparse_feature_ids = [
        str(feature_id) for feature_id in config.get("user_sparse_feature_ids", ["103", "104", "105", "109"])
    ]
    user_array_feature_ids = [
        str(feature_id) for feature_id in config.get("user_array_feature_ids", ["106", "107", "108", "110"])
    ]
    user_array_max_len = int(config.get("user_array_max_len", 5))
    if user_feat_arg_path is not None:
        user_feat_path = str(Path(user_feat_arg_path).expanduser().resolve())
    elif config.get("user_feat_path"):
        user_feat_path = str(Path(str(config.get("user_feat_path"))).expanduser().resolve())
    else:
        user_feat_path = None
    return (
        load_user_feature_store(
            user_feat_path=user_feat_path,
            sparse_feature_ids=user_sparse_feature_ids,
            array_feature_ids=user_array_feature_ids,
            array_max_len=user_array_max_len,
            scanner_batch_size=int(scanner_batch_size),
        ),
        user_feat_path,
    )


def build_generative_model(
    *,
    architecture: str,
    config: Mapping[str, object],
    sid_vocab_sizes: list[int],
    action_vocab_size: int,
    max_seq_len: int,
    user_feature_store: UserFeatureStore,
    item_feature_lookup: ItemFeatureLookup | None = None,
    item_tower_role: str = "retrieval",
) -> torch.nn.Module:
    if str(architecture).strip().lower() == "encoder_decoder":
        return EncoderDecoderSidModel(
            sid_vocab_sizes=sid_vocab_sizes,
            max_seq_len=int(max_seq_len),
            hidden_size=int(config["hidden_size"]),
            num_layers=int(config["num_layers"]),
            num_heads=int(config["num_heads"]),
            ffn_hidden_size=int(config["ffn_hidden_size"]),
            dropout=float(config["dropout"]),
            action_vocab_size=int(action_vocab_size),
            user_hash_size=int(config.get("user_hash_size", 200_003)),
            user_feature_hash_size=int(config.get("user_feature_hash_size", 50_003)),
            user_sparse_feature_count=user_feature_store.sparse_feature_count,
            user_array_feature_count=user_feature_store.array_feature_count,
            user_array_max_len=user_feature_store.array_max_len,
            gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
        )
    if item_feature_lookup is None:
        raise RuntimeError("decoder_only model initialization requires item_feature_lookup.")
    item_embedding_dim = int(config.get("item_tower_output_dim", config.get("item_embedding_dim", config["hidden_size"])))
    item_tower_role = str(item_tower_role).strip().lower()
    if item_tower_role not in {"tokenizer", "retrieval"}:
        raise ValueError(f"Unsupported item_tower_role={item_tower_role!r}.")
    item_tower = TrainableItemTower(
        max_item_id=int(item_feature_lookup.max_item_id),
        feature_ids=tuple(item_feature_lookup.feature_ids),
        feature_vocab_sizes=tuple(item_feature_lookup.feature_vocab_sizes),
        output_dim=int(item_embedding_dim),
        item_id_dim=int(
            config.get(
                "retrieval_item_id_dim",
                config.get("item_tower_item_id_dim", min(128, int(config["hidden_size"]))),
            )
        ),
        sparse_base_dim=int(config.get("item_tower_sparse_base_dim", int(config["hidden_size"]))),
        item_hash_size=int(config.get("item_tower_item_hash_size", 1_000_003)),
        dropout=float(config.get("item_tower_dropout", 0.1)),
        use_item_id_embedding=bool(
            config.get(
                "retrieval_use_item_id_embedding",
                config.get("item_tower_use_item_id_embedding", True),
            )
        ),
        normalize_output=bool(config.get("item_tower_normalize_output", True)),
        tokenizer_feature_ids=_as_string_tuple(config.get("tokenizer_item_feature_ids"), FINALIST_ITEM_FEATURE_IDS),
        retrieval_feature_ids=_as_string_tuple(config.get("retrieval_item_feature_ids"), FINALIST_ITEM_FEATURE_IDS),
        tokenizer_mm81_dim=int(item_feature_lookup.mm81_dim),
        retrieval_mm81_dim=int(item_feature_lookup.mm81_dim),
        retrieval_mm82_dim=int(item_feature_lookup.mm82_dim),
        mm_projection_dim=int(config.get("item_tower_mm_projection_dim", 128)),
        retrieval_cross_feature_pairs=_parse_cross_feature_pairs(config.get("retrieval_cross_feature_pairs")),
        retrieval_cross_hash_size=int(config.get("retrieval_cross_hash_size", 200_003)),
        retrieval_cross_dim=(
            None
            if config.get("retrieval_cross_dim") is None
            else int(config.get("retrieval_cross_dim"))
        ),
        include_tokenizer_tower=item_tower_role == "tokenizer",
        include_retrieval_tower=item_tower_role == "retrieval",
    )
    return GenerativeSequentialTransducer(
        sid_vocab_sizes=sid_vocab_sizes,
        item_embedding_dim=int(item_embedding_dim),
        item_tower=item_tower,
        action_vocab_size=int(action_vocab_size),
        max_seq_len=int(max_seq_len),
        hidden_size=int(config["hidden_size"]),
        num_layers=int(config["num_layers"]),
        num_heads=int(config["num_heads"]),
        ffn_hidden_size=int(config["ffn_hidden_size"]),
        dropout=float(config["dropout"]),
        time_gap_bucket_count=int(config.get("time_gap_bucket_count", 64)),
        similarity_function=str(config.get("similarity_function", "cosine")),
        user_hash_size=int(config.get("user_hash_size", 200_003)),
        user_feature_hash_size=int(config.get("user_feature_hash_size", 50_003)),
        user_sparse_feature_count=user_feature_store.sparse_feature_count,
        user_array_feature_count=user_feature_store.array_feature_count,
        user_array_max_len=user_feature_store.array_max_len,
        gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
    )


def load_user_feature_store(
    user_feat_path: str | None,
    sparse_feature_ids: list[str],
    array_feature_ids: list[str],
    array_max_len: int,
    scanner_batch_size: int,
) -> UserFeatureStore:
    if not user_feat_path:
        return UserFeatureStore.empty(
            sparse_feature_ids=sparse_feature_ids,
            array_feature_ids=array_feature_ids,
            array_max_len=array_max_len,
        )
    return UserFeatureStore.from_parquet(
        path=user_feat_path,
        sparse_feature_ids=sparse_feature_ids,
        array_feature_ids=array_feature_ids,
        array_max_len=array_max_len,
        batch_size=scanner_batch_size,
    )


def resolve_item_feature_lookup_from_config(
    *,
    config: Mapping[str, object],
    item_feat_arg_path: str | Path | None,
    indexer_arg_path: str | Path | None,
    mm81_emb_arg_path: str | Path | None = None,
    mm82_emb_arg_path: str | Path | None = None,
    item_ids: list[int] | tuple[int, ...],
    scanner_batch_size: int,
) -> tuple[ItemFeatureLookup | None, str | None, str | None]:
    if item_feat_arg_path is not None:
        item_feat_path = str(Path(item_feat_arg_path).expanduser().resolve())
    elif config.get("item_feat_path"):
        item_feat_path = str(Path(str(config.get("item_feat_path"))).expanduser().resolve())
    else:
        raise ValueError("use_item_tower=true requires --item-feat-path or config.item_feat_path.")

    if indexer_arg_path is not None:
        indexer_path = str(Path(indexer_arg_path).expanduser().resolve())
    elif config.get("indexer_path"):
        indexer_path = str(Path(str(config.get("indexer_path"))).expanduser().resolve())
    else:
        raise ValueError("use_item_tower=true requires --indexer-path or config.indexer_path.")

    if mm81_emb_arg_path is not None:
        mm81_emb_path = str(Path(mm81_emb_arg_path).expanduser().resolve())
    elif config.get("mm81_emb_path"):
        mm81_emb_path = str(Path(str(config.get("mm81_emb_path"))).expanduser().resolve())
    else:
        mm81_emb_path = None

    if mm82_emb_arg_path is not None:
        mm82_emb_path = str(Path(mm82_emb_arg_path).expanduser().resolve())
    elif config.get("mm82_emb_path") and bool(config.get("retrieval_use_mm82", False)):
        mm82_emb_path = str(Path(str(config.get("mm82_emb_path"))).expanduser().resolve())
    else:
        mm82_emb_path = None

    feature_ids = tuple(
        str(feature_id)
        for feature_id in config.get("item_feature_ids", list(FINALIST_ITEM_FEATURE_IDS))
    )
    feature_maps = load_indexer_feature_maps(indexer_path=indexer_path, feature_ids=feature_ids)
    vocab_sizes = feature_vocab_sizes(feature_maps, feature_ids)
    lookup_item_ids = sorted({int(item_id) for item_id in item_ids if int(item_id) > 0})
    if not lookup_item_ids:
        lookup_item_ids = sorted(int(item_id) for item_id in load_indexer_item_map(indexer_path).values() if int(item_id) > 0)
    store = load_item_sparse_feature_store(
        item_feat_path=item_feat_path,
        item_ids=lookup_item_ids,
        feature_ids=feature_ids,
        feature_indexers=feature_maps,
        batch_size=int(scanner_batch_size),
        log_every_batches=int(config.get("item_feat_log_every", 20)),
    )
    indexer_item_map = None
    mm81_store = None
    if mm81_emb_path:
        indexer_item_map = load_indexer_item_map(indexer_path)
        mm81_store = load_mm_embedding_store(
            mm_emb_path=mm81_emb_path,
            indexer_item_map=indexer_item_map,
            batch_size=int(config.get("mm_emb_batch_size", 100_000)),
            log_every_batches=int(config.get("mm_scan_log_every", 10)),
            source_name="mm81",
        )
    mm82_store = None
    if mm82_emb_path:
        if indexer_item_map is None:
            indexer_item_map = load_indexer_item_map(indexer_path)
        mm82_store = load_mm_embedding_store(
            mm_emb_path=mm82_emb_path,
            indexer_item_map=indexer_item_map,
            batch_size=int(config.get("mm82_emb_batch_size", config.get("mm_emb_batch_size", 50_000))),
            log_every_batches=int(config.get("mm_scan_log_every", 10)),
            source_name="mm82",
        )
    return (
        ItemFeatureLookup.from_sparse_store(
            store,
            feature_vocab_sizes=vocab_sizes,
            mm81_store=mm81_store,
            mm82_store=mm82_store,
        ),
        item_feat_path,
        indexer_path,
    )
