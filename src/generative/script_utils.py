from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from src.generative.dataset import SidTokenLayout, UserFeatureStore, resolve_behavior_and_token_lengths
from src.generative.item_embedding_store import ItemEmbeddingStore
from src.generative.model import DenseEventDecoderModel, EncoderDecoderSidModel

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
        return resolve_behavior_and_token_lengths(
            token_layout=token_layout,
            max_behavior_len=config.get("max_behavior_len"),
            max_seq_len=config.get("max_seq_len"),
        )
    max_behavior_len = max(1, int(config.get("max_behavior_len", 100)))
    return max_behavior_len, int(max_behavior_len) + 1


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
    item_embedding_store: ItemEmbeddingStore | None = None,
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
    if item_embedding_store is None:
        raise RuntimeError("decoder_only model initialization requires item_embedding_store.")
    return DenseEventDecoderModel(
        sid_vocab_sizes=sid_vocab_sizes,
        item_embedding_dim=int(item_embedding_store.embedding_dim),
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


def load_item_embedding_store(
    item_embedding_path: str | None,
    *,
    embedding_dtype: torch.dtype = torch.float32,
) -> ItemEmbeddingStore | None:
    if not item_embedding_path:
        return None
    return ItemEmbeddingStore.from_parquet(
        embedding_path=str(Path(item_embedding_path).expanduser().resolve()),
        dtype=embedding_dtype,
    )
