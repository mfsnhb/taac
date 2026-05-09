from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain
import logging
from pathlib import Path
from typing import Any, Iterable

import pyarrow.dataset as ds
import torch
from torch.utils.data import IterableDataset, get_worker_info

from src.utils.parsing import safe_int


LOGGER = logging.getLogger(__name__)


def _safe_int(value: Any) -> int | None:
    return safe_int(value)


def _extract_feature_values(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, dict):
        cold_start = value.get("cold_start")
        if cold_start is not None:
            cold_start_value = _safe_int(cold_start)
            if cold_start_value is not None and cold_start_value != 0:
                return []
        if "feature_value" in value:
            return _extract_feature_values(value.get("feature_value"))
        if "value" in value:
            return _extract_feature_values(value.get("value"))
        return []
    if isinstance(value, (list, tuple)):
        output: list[int] = []
        for item in value:
            output.extend(_extract_feature_values(item))
        return output
    parsed = _safe_int(value)
    if parsed is None or parsed <= 0:
        return []
    return [parsed]


@dataclass(frozen=True, slots=True)
class GSTTargetLogQ:
    item_logq: torch.Tensor
    min_logq: float
    supervised_position_count: int
    unique_item_count: int
    sampling_item_ids: torch.Tensor
    sampling_probs: torch.Tensor
    sampling_power: float


@dataclass(slots=True)
class SidTokenLayout:
    sid_vocab_sizes: tuple[int, ...] | list[int]
    action_vocab_size: int = 8
    pad_token_id: int = 0
    bos_token_id: int = 1
    sep_token_id: int = 2
    user_token_id: int = 3
    action_offset: int = field(init=False)
    sid_level_offsets: tuple[int, ...] = field(init=False)
    sid_token_ranges: tuple[tuple[int, int], ...] = field(init=False)
    total_vocab_size: int = field(init=False)
    num_sid_levels: int = field(init=False)

    def __post_init__(self) -> None:
        sid_vocab_sizes = tuple(int(size) for size in self.sid_vocab_sizes)
        if not sid_vocab_sizes:
            raise ValueError("sid_vocab_sizes must not be empty.")
        if any(size <= 1 for size in sid_vocab_sizes):
            raise ValueError(f"Each sid vocab size must be > 1, got {sid_vocab_sizes}")
        self.sid_vocab_sizes = sid_vocab_sizes
        self.action_vocab_size = max(1, int(self.action_vocab_size))

        action_offset = int(self.user_token_id) + 1
        sid_offsets: list[int] = []
        sid_ranges: list[tuple[int, int]] = []
        current = action_offset + self.action_vocab_size
        for vocab_size in self.sid_vocab_sizes:
            sid_size = int(vocab_size) - 1
            start = current
            end = current + sid_size
            sid_offsets.append(start)
            sid_ranges.append((start, end))
            current = end

        self.action_offset = action_offset
        self.sid_level_offsets = tuple(sid_offsets)
        self.sid_token_ranges = tuple(sid_ranges)
        self.total_vocab_size = int(current)
        self.num_sid_levels = len(self.sid_vocab_sizes)

    def action_token(self, action_type: int) -> int:
        action_id = int(action_type)
        if action_id < 0:
            action_id = 0
        if action_id >= self.action_vocab_size:
            action_id = self.action_vocab_size - 1
        return self.action_offset + action_id

    def sid_token(self, level: int, sid_value: int) -> int:
        if level < 0 or level >= self.num_sid_levels:
            raise ValueError(f"Invalid SID level={level}.")
        sid_id = int(sid_value)
        sid_capacity = int(self.sid_vocab_sizes[level]) - 1
        if sid_id < 0:
            sid_id = 0
        if sid_id >= sid_capacity:
            sid_id = sid_capacity - 1
        return int(self.sid_level_offsets[level]) + sid_id

    def sid_from_token(self, level: int, token_id: int) -> int:
        start, end = self.sid_token_ranges[level]
        token = int(token_id)
        if token < start or token >= end:
            raise ValueError(f"Token {token_id} is not in SID level {level} range [{start}, {end}).")
        return token - start

    def sid_token_range(self, level: int) -> tuple[int, int]:
        return self.sid_token_ranges[level]


def resolve_sequence_and_token_lengths(
    token_layout: SidTokenLayout,
    *,
    max_len: int | None = None,
    max_seq_len: int | None = None,
) -> tuple[int, int]:
    event_token_width = int(token_layout.num_sid_levels) + 2
    min_token_len = 1 + event_token_width

    if max_len is not None:
        resolved_len = max(1, int(max_len))
        resolved_token_len = 1 + resolved_len * event_token_width
        return resolved_len, resolved_token_len

    if max_seq_len is None:
        raise ValueError("Either max_len or max_seq_len must be provided.")

    resolved_token_len = int(max_seq_len)
    if resolved_token_len < min_token_len:
        raise ValueError(
            f"max_seq_len must be >= {min_token_len} for {token_layout.num_sid_levels} SID levels, "
            f"got {resolved_token_len}."
        )
    resolved_len = max(1, (resolved_token_len - 1) // event_token_width)
    return resolved_len, resolved_token_len


class UserFeatureStore:
    def __init__(
        self,
        sparse_feature_ids: tuple[str, ...],
        array_feature_ids: tuple[str, ...],
        array_max_len: int,
        sparse_by_user: dict[int, tuple[int, ...]] | None = None,
        arrays_by_user: dict[int, tuple[tuple[int, ...], ...]] | None = None,
    ) -> None:
        self.sparse_feature_ids = sparse_feature_ids
        self.array_feature_ids = array_feature_ids
        self.array_max_len = max(1, int(array_max_len))
        self._sparse_by_user = sparse_by_user or {}
        self._arrays_by_user = arrays_by_user or {}

    @classmethod
    def empty(
        cls,
        sparse_feature_ids: list[str] | tuple[str, ...],
        array_feature_ids: list[str] | tuple[str, ...],
        array_max_len: int = 5,
    ) -> UserFeatureStore:
        return cls(
            sparse_feature_ids=tuple(str(feature_id) for feature_id in sparse_feature_ids),
            array_feature_ids=tuple(str(feature_id) for feature_id in array_feature_ids),
            array_max_len=int(array_max_len),
        )

    @classmethod
    def from_parquet(
        cls,
        path: str,
        sparse_feature_ids: list[str] | tuple[str, ...],
        array_feature_ids: list[str] | tuple[str, ...],
        array_max_len: int = 5,
        batch_size: int = 100_000,
    ) -> UserFeatureStore:
        sparse_ids = tuple(str(feature_id) for feature_id in sparse_feature_ids)
        array_ids = tuple(str(feature_id) for feature_id in array_feature_ids)
        dataset = ds.dataset(str(path), format="parquet")
        schema_names = set(dataset.schema.names)
        if "user_id" not in schema_names:
            raise ValueError(f"user_id column not found in user feature parquet: {path}")

        available_sparse_ids = [feature_id for feature_id in sparse_ids if feature_id in schema_names]
        available_array_ids = [feature_id for feature_id in array_ids if feature_id in schema_names]
        columns = ["user_id", *available_sparse_ids, *available_array_ids]
        scanner = dataset.scanner(columns=columns, batch_size=int(batch_size))

        sparse_by_user: dict[int, tuple[int, ...]] = {}
        arrays_by_user: dict[int, tuple[tuple[int, ...], ...]] = {}

        for batch in scanner.to_batches():
            data = batch.to_pydict()
            user_ids = data["user_id"]
            for row_idx, raw_user_id in enumerate(user_ids):
                user_id = _safe_int(raw_user_id)
                if user_id is None:
                    continue
                sparse_values: list[int] = []
                for feature_id in sparse_ids:
                    if feature_id not in data:
                        sparse_values.append(0)
                        continue
                    values = _extract_feature_values(data[feature_id][row_idx])
                    sparse_values.append(values[0] if values else 0)

                array_values: list[tuple[int, ...]] = []
                for feature_id in array_ids:
                    if feature_id not in data:
                        array_values.append(tuple())
                        continue
                    values = _extract_feature_values(data[feature_id][row_idx])
                    array_values.append(tuple(values[: int(array_max_len)]))

                sparse_by_user[int(user_id)] = tuple(sparse_values)
                arrays_by_user[int(user_id)] = tuple(array_values)

        return cls(
            sparse_feature_ids=sparse_ids,
            array_feature_ids=array_ids,
            array_max_len=int(array_max_len),
            sparse_by_user=sparse_by_user,
            arrays_by_user=arrays_by_user,
        )

    @property
    def sparse_feature_count(self) -> int:
        return len(self.sparse_feature_ids)

    @property
    def array_feature_count(self) -> int:
        return len(self.array_feature_ids)

    def encode_user_features(self, user_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sparse_values = self._sparse_by_user.get(int(user_id))
        if sparse_values is None:
            sparse_values = tuple(0 for _ in self.sparse_feature_ids)
        array_values = self._arrays_by_user.get(int(user_id))
        if array_values is None:
            array_values = tuple(tuple() for _ in self.array_feature_ids)

        sparse_tensor = torch.tensor(sparse_values, dtype=torch.long)
        array_tensor = torch.zeros((len(self.array_feature_ids), self.array_max_len), dtype=torch.long)
        array_mask = torch.zeros((len(self.array_feature_ids), self.array_max_len), dtype=torch.bool)
        for feat_idx, values in enumerate(array_values):
            if feat_idx >= len(self.array_feature_ids):
                break
            for value_idx, value in enumerate(values[: self.array_max_len]):
                parsed = _safe_int(value)
                if parsed is None or parsed <= 0:
                    continue
                array_tensor[feat_idx, value_idx] = int(parsed)
                array_mask[feat_idx, value_idx] = True
        return sparse_tensor, array_tensor, array_mask


def _normalize_event(event: Any) -> tuple[int, int, int] | None:
    if event is None:
        return None
    if isinstance(event, dict):
        item_id = event.get("item_id")
        action_type = event.get("action_type")
        timestamp = event.get("timestamp")
    else:
        values = list(event)
        if len(values) != 3:
            return None
        item_id, action_type, timestamp = values
    if item_id is None or action_type is None or timestamp is None:
        return None
    return int(item_id), int(action_type), int(timestamp)


def filter_events_with_sid(
    seq: list[Any],
    item_to_sid: dict[int, tuple[int, ...]],
) -> list[tuple[int, tuple[int, ...], int, int]]:
    output: list[tuple[int, tuple[int, ...], int, int]] = []
    unknown_sid = item_to_sid.get(0)
    for event in seq:
        normalized = _normalize_event(event)
        if normalized is None:
            continue
        item_id, action_type, timestamp = normalized
        sid_tuple = item_to_sid.get(int(item_id))
        if sid_tuple is None:
            if unknown_sid is None:
                continue
            sid_tuple = unknown_sid
        output.append((int(item_id), sid_tuple, int(action_type), int(timestamp)))
    return output


def _gst_next_item_targets(
    events: list[tuple[int, tuple[int, ...], int, int]],
) -> list[tuple[int, tuple[int, ...], int] | None]:
    targets: list[tuple[int, tuple[int, ...], int] | None] = [None] * len(events)
    for event_idx in range(len(events) - 1):
        item_id, sid_tuple, action_type, _ = events[event_idx + 1]
        targets[event_idx] = (int(item_id), sid_tuple, int(action_type))
    return targets


def _time_gap_bucket_id(
    current_timestamp: int | None,
    previous_timestamp: int | None,
    bucket_count: int,
) -> int:
    if (
        current_timestamp is None
        or previous_timestamp is None
        or int(current_timestamp) <= 0
        or int(previous_timestamp) <= 0
        or int(bucket_count) <= 1
    ):
        return 0
    delta_seconds = max(0, int(current_timestamp) - int(previous_timestamp))
    if delta_seconds <= 0:
        return 1
    bucket = delta_seconds.bit_length()
    return min(int(bucket_count) - 1, max(1, int(bucket)))


def _build_gst_input_tensors(
    *,
    user_id: int,
    history_events: list[tuple[int, tuple[int, ...], int, int | None]],
    user_feature_store: UserFeatureStore,
    max_len: int,
    time_gap_bucket_count: int,
) -> dict[str, torch.Tensor]:
    history_events = history_events[-max_len:]
    sequence_len = int(max_len)

    event_item_ids = torch.zeros(sequence_len, dtype=torch.long)
    event_action_ids = torch.zeros(sequence_len, dtype=torch.long)
    event_time_gap_ids = torch.zeros(sequence_len, dtype=torch.long)
    token_type_ids = torch.zeros(sequence_len, dtype=torch.long)
    event_mask = torch.zeros(sequence_len, dtype=torch.bool)

    previous_timestamp: int | None = None
    for event_idx, (item_id, _, action_type, timestamp) in enumerate(history_events):
        event_item_ids[event_idx] = int(item_id)
        event_action_ids[event_idx] = int(action_type)
        event_time_gap_ids[event_idx] = int(
            _time_gap_bucket_id(
                current_timestamp=timestamp,
                previous_timestamp=previous_timestamp,
                bucket_count=int(time_gap_bucket_count),
            )
        )
        event_mask[event_idx] = True
        previous_timestamp = None if timestamp is None else int(timestamp)

    user_sparse, user_array, user_array_mask = user_feature_store.encode_user_features(int(user_id))
    return {
        "event_item_ids": event_item_ids,
        "event_action_ids": event_action_ids,
        "event_time_gap_ids": event_time_gap_ids,
        "token_type_ids": token_type_ids,
        "event_mask": event_mask,
        "user_sparse": user_sparse,
        "user_array": user_array,
        "user_array_mask": user_array_mask,
        "user_id": torch.tensor(int(user_id), dtype=torch.long),
    }


def _build_gst_training_sample(
    *,
    user_id: int,
    events: list[tuple[int, tuple[int, ...], int, int]],
    user_feature_store: UserFeatureStore,
    max_len: int,
    time_gap_bucket_count: int,
    click_action: int,
    exposure_negative_loss_weight: float,
) -> dict[str, torch.Tensor] | None:
    if len(events) < 2:
        return None
    events = events[-max_len:]
    if len(events) < 2:
        return None
    base = _build_gst_input_tensors(
        user_id=int(user_id),
        history_events=events,
        user_feature_store=user_feature_store,
        max_len=int(max_len),
        time_gap_bucket_count=int(time_gap_bucket_count),
    )
    sequence_len = int(max_len)
    sid_level_count = len(events[0][1])
    target_item_ids = torch.zeros(sequence_len, dtype=torch.long)
    target_sid_values = torch.zeros((sequence_len, sid_level_count), dtype=torch.long)
    target_loss_weights = torch.zeros(sequence_len, dtype=torch.float32)
    loss_mask = torch.zeros(sequence_len, dtype=torch.bool)

    next_item_by_position = _gst_next_item_targets(events=events)

    for position_idx, target in enumerate(next_item_by_position):
        if position_idx >= sequence_len:
            break
        if target is None:
            continue
        target_item_id, target_sid, target_action = target
        target_item_ids[position_idx] = int(target_item_id)
        target_sid_values[position_idx] = torch.tensor(tuple(int(value) for value in target_sid), dtype=torch.long)
        target_loss_weights[position_idx] = 1.0 if int(target_action) == int(click_action) else float(exposure_negative_loss_weight)
        loss_mask[position_idx] = True

    if not bool(loss_mask.any()):
        return None
    base["target_item_ids"] = target_item_ids
    base["target_sid_values"] = target_sid_values
    base["target_loss_weights"] = target_loss_weights
    base["loss_mask"] = loss_mask
    return base


def _build_gst_eval_sample(
    *,
    user_id: int,
    history_events: list[tuple[int, tuple[int, ...], int, int | None]],
    target_item_id: int,
    user_feature_store: UserFeatureStore,
    max_len: int,
    time_gap_bucket_count: int,
) -> dict[str, torch.Tensor] | None:
    if not history_events:
        return None
    history_events = history_events[-max_len:]
    if not history_events:
        return None
    base = _build_gst_input_tensors(
        user_id=int(user_id),
        history_events=history_events,
        user_feature_store=user_feature_store,
        max_len=int(max_len),
        time_gap_bucket_count=int(time_gap_bucket_count),
    )
    base["target_item_id"] = torch.tensor(int(target_item_id), dtype=torch.long)
    return base


def _build_item_sid_lookup_tensors(
    item_to_sid: dict[int, tuple[int, ...]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    first_sid = next(iter(item_to_sid.values()), None)
    if first_sid is None:
        raise ValueError("item_to_sid must not be empty.")
    sid_levels = len(first_sid)
    item_count = len(item_to_sid)
    item_ids = np.fromiter(item_to_sid.keys(), dtype=np.int64, count=item_count)
    sid_values = np.fromiter(
        chain.from_iterable(item_to_sid.values()),
        dtype=np.int32,
        count=item_count * sid_levels,
    ).reshape(item_count, sid_levels)
    sid_lookup = torch.zeros((int(item_ids.max(initial=0)) + 1, sid_levels), dtype=torch.int32)
    sid_valid = torch.zeros(sid_lookup.shape[0], dtype=torch.bool)
    item_id_tensor = torch.from_numpy(item_ids)
    sid_value_tensor = torch.from_numpy(sid_values)
    sid_lookup[item_id_tensor] = sid_value_tensor
    sid_valid[item_id_tensor] = True
    unknown_sid = sid_lookup[0].clone() if 0 in item_to_sid else None
    return sid_lookup.contiguous(), sid_valid.contiguous(), unknown_sid


def _lookup_history_action_sid_tensors(
    *,
    history_item_ids: torch.Tensor,
    history_action_types: torch.Tensor,
    sid_lookup: torch.Tensor,
    sid_valid: torch.Tensor,
    unknown_sid: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    event_count = min(int(history_item_ids.numel()), int(history_action_types.numel()))
    if event_count <= 0:
        return None
    item_ids = history_item_ids[:event_count]
    action_types = history_action_types[:event_count]
    max_item_id = int(sid_lookup.shape[0] - 1)
    bounded_item_ids = item_ids.clamp(min=0, max=max_item_id)
    item_in_range = (item_ids >= 0) & (item_ids <= max_item_id)
    sid_rows = sid_lookup.index_select(0, bounded_item_ids).to(dtype=torch.long)
    sid_known = item_in_range & sid_valid.index_select(0, bounded_item_ids)
    if unknown_sid is None:
        valid_events = sid_known
    else:
        sid_rows = torch.where(sid_known.unsqueeze(1), sid_rows, unknown_sid.to(dtype=torch.long).unsqueeze(0))
        valid_events = item_in_range
    if not bool(valid_events.any()):
        return None
    return action_types[valid_events].to(dtype=torch.long), sid_rows[valid_events]


def _build_encoder_token_tensors(
    *,
    history_action_types: torch.Tensor,
    history_sid_values: torch.Tensor,
    token_layout: SidTokenLayout,
    max_len: int,
    token_seq_len: int,
    sid_token_offsets: torch.Tensor,
    sid_value_max: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    event_count = min(int(history_action_types.numel()), int(history_sid_values.shape[0]))
    if event_count <= 0:
        return None
    if max_len < 1:
        raise ValueError(f"max_len must be >= 1, got {max_len}")
    if token_seq_len < 2:
        raise ValueError(f"token_seq_len must be >= 2, got {token_seq_len}")
    if event_count > int(max_len):
        history_action_types = history_action_types[-int(max_len) :]
        history_sid_values = history_sid_values[-int(max_len) :]
        event_count = int(history_action_types.numel())

    action_tokens = history_action_types.clamp(min=0, max=int(token_layout.action_vocab_size - 1))
    action_tokens = action_tokens + int(token_layout.action_offset)
    sid_tokens = history_sid_values.to(dtype=torch.long).clamp(min=0)
    sid_tokens = torch.minimum(sid_tokens, sid_value_max.unsqueeze(0)) + sid_token_offsets.unsqueeze(0)

    event_tokens = torch.empty((event_count, int(history_sid_values.shape[1]) + 2), dtype=torch.long)
    event_tokens[:, 0] = action_tokens
    event_tokens[:, 1:-1] = sid_tokens
    event_tokens[:, -1] = int(token_layout.sep_token_id)
    flat_event_tokens = event_tokens.reshape(-1)
    total_token_count = 1 + int(flat_event_tokens.numel())
    if total_token_count > token_seq_len:
        raise ValueError(
            f"Tokenized history length {total_token_count} exceeds token_seq_len={token_seq_len}. "
            "Check max_len/token_seq_len alignment."
        )

    token_tensor = torch.zeros(token_seq_len, dtype=torch.long)
    mask_tensor = torch.zeros(token_seq_len, dtype=torch.bool)
    token_tensor[0] = int(token_layout.user_token_id)
    token_tensor[1:total_token_count] = flat_event_tokens
    mask_tensor[:total_token_count] = True
    return token_tensor, mask_tensor


def _build_encoder_decoder_target_tensors(
    *,
    target_sid_values: torch.Tensor,
    token_layout: SidTokenLayout,
    click_action: int,
    sid_token_offsets: torch.Tensor,
    sid_value_max: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sid_tokens = target_sid_values.to(dtype=torch.long).flatten().clamp(min=0)
    sid_tokens = torch.minimum(sid_tokens, sid_value_max) + sid_token_offsets
    level_count = int(sid_tokens.numel())
    if level_count <= 0:
        raise ValueError("target_sid_values must not be empty.")
    click_token = int(token_layout.action_token(int(click_action)))
    input_tensor = torch.empty(level_count + 1, dtype=torch.long)
    target_tensor = torch.empty(level_count + 1, dtype=torch.long)
    loss_mask_tensor = torch.zeros(level_count + 1, dtype=torch.bool)
    input_tensor[0] = int(token_layout.bos_token_id)
    input_tensor[1] = click_token
    if level_count > 1:
        input_tensor[2:] = sid_tokens[:-1]
    target_tensor[0] = click_token
    target_tensor[1:] = sid_tokens
    loss_mask_tensor[1:] = True
    input_mask = torch.ones_like(input_tensor, dtype=torch.bool)
    return input_tensor, input_mask, target_tensor, loss_mask_tensor


def _stack_tensor_samples(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not samples:
        raise ValueError("Cannot stack empty samples.")
    keys = tuple(samples[0].keys())
    output: dict[str, torch.Tensor] = {}
    for key in keys:
        output[key] = torch.stack([sample[key] for sample in samples], dim=0)
    return output


def _lookup_item_logq(item_ids: torch.Tensor, item_logq: torch.Tensor, min_logq: float) -> torch.Tensor:
    bounded_item_ids = item_ids.clamp(min=0)
    output = torch.full(bounded_item_ids.shape, float(min_logq), dtype=torch.float32)
    in_range = bounded_item_ids < int(item_logq.shape[0])
    if bool(in_range.any()):
        output[in_range] = item_logq.index_select(0, bounded_item_ids[in_range].to(dtype=torch.long))
    return output


def _sample_batch_shared_negatives(
    *,
    batch: dict[str, torch.Tensor],
    negative_count: int,
    fallback_item_pool: torch.Tensor,
    sampling_item_ids: torch.Tensor | None,
    sampling_probs: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if int(negative_count) <= 0:
        return torch.empty((0,), dtype=torch.long), None
    if sampling_item_ids is None or sampling_probs is None:
        if int(fallback_item_pool.numel()) == 0:
            raise ValueError("Cannot sample InfoNCE negatives from an empty item pool.")
        indices = torch.randint(0, int(fallback_item_pool.numel()), (int(negative_count),), dtype=torch.long)
        return fallback_item_pool.index_select(0, indices).to(dtype=torch.long), None

    seen_item_ids = batch["event_item_ids"][batch["event_mask"]]
    seen_item_ids = torch.unique(seen_item_ids[seen_item_ids > 0])
    allowed_mask = torch.ones_like(sampling_item_ids, dtype=torch.bool)
    if int(seen_item_ids.numel()) > 0:
        allowed_mask = ~torch.isin(sampling_item_ids, seen_item_ids)
    if not bool(allowed_mask.any()):
        raise ValueError("Cannot sample InfoNCE negatives after excluding all batch history items.")
    allowed_item_ids = sampling_item_ids[allowed_mask]
    allowed_probs = sampling_probs[allowed_mask].to(dtype=torch.float32)
    allowed_probs = allowed_probs / allowed_probs.sum()
    indices = torch.multinomial(allowed_probs, num_samples=int(negative_count), replacement=True)
    negative_item_ids = allowed_item_ids.index_select(0, indices).to(dtype=torch.long)
    negative_logq = allowed_probs.index_select(0, indices).log().to(dtype=torch.float32)
    return negative_item_ids, negative_logq


def _add_infonce_negative_pool(
    *,
    batch: dict[str, torch.Tensor],
    negative_item_ids: torch.Tensor,
    negative_logq: torch.Tensor | None,
    item_logq: torch.Tensor | None,
    min_logq: float | None,
) -> dict[str, torch.Tensor]:
    if int(negative_item_ids.numel()) == 0:
        return batch
    batch["infonce_negative_item_ids"] = negative_item_ids
    if negative_logq is not None:
        batch["negative_logq"] = negative_logq
    elif item_logq is not None and min_logq is not None:
        batch["negative_logq"] = _lookup_item_logq(negative_item_ids, item_logq, float(min_logq))
    return batch


class SidTensorLookup:
    def __init__(self, item_to_sid: dict[int, tuple[int, ...]]) -> None:
        sid_lookup, sid_valid, unknown_sid = _build_item_sid_lookup_tensors(item_to_sid)
        self.sid_lookup = sid_lookup
        self.sid_valid = sid_valid
        self.unknown_sid = unknown_sid
        self.max_item_id = int(sid_lookup.shape[0] - 1)

    def resolve_target(self, target_item_id: int) -> torch.Tensor | None:
        if 0 <= int(target_item_id) <= self.max_item_id and bool(self.sid_valid[int(target_item_id)]):
            return self.sid_lookup[int(target_item_id)].to(dtype=torch.long)
        if self.unknown_sid is None:
            return None
        return self.unknown_sid.to(dtype=torch.long)

    def history_action_sid_tensors(
        self,
        *,
        history_item_ids: torch.Tensor,
        history_action_types: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        return _lookup_history_action_sid_tensors(
            history_item_ids=history_item_ids,
            history_action_types=history_action_types,
            sid_lookup=self.sid_lookup,
            sid_valid=self.sid_valid,
            unknown_sid=self.unknown_sid,
        )


def _build_next_item_logq_tensor(item_counts: dict[int, int], sampling_power: float = 0.75) -> GSTTargetLogQ:
    if not item_counts:
        raise ValueError("Cannot build GST target logq from empty item counts.")
    filtered_counts = {int(item_id): int(count) for item_id, count in item_counts.items() if int(item_id) >= 0 and int(count) > 0}
    if not filtered_counts:
        raise ValueError("Cannot build GST target logq from empty positive item counts.")
    max_item_id = max(max(filtered_counts), 0)
    power = float(sampling_power)
    sampling_item_ids = torch.tensor(sorted(item_id for item_id in filtered_counts if item_id > 0), dtype=torch.long)
    if int(sampling_item_ids.numel()) == 0:
        raise ValueError("Cannot build GST target sampling distribution without positive item ids.")
    count_tensor = torch.tensor([filtered_counts[int(item_id)] for item_id in sampling_item_ids.tolist()], dtype=torch.float64)
    weight_tensor = count_tensor.pow(power)
    sampling_probs = (weight_tensor / weight_tensor.sum()).to(dtype=torch.float32).contiguous()
    log_probs = sampling_probs.to(dtype=torch.float64).log().to(dtype=torch.float32)
    min_logq = float(log_probs.min().item())
    item_logq = torch.full((int(max_item_id) + 1,), float(min_logq), dtype=torch.float32)
    item_logq[sampling_item_ids] = log_probs
    return GSTTargetLogQ(
        item_logq=item_logq.contiguous(),
        min_logq=float(min_logq),
        supervised_position_count=int(sum(filtered_counts.values())),
        unique_item_count=int(len(filtered_counts)),
        sampling_item_ids=sampling_item_ids.contiguous(),
        sampling_probs=sampling_probs,
        sampling_power=float(power),
    )


def build_next_item_target_logq(
    *,
    seq_path: str | Path,
    max_len: int,
    scanner_batch_size: int = 2048,
    sampling_power: float = 0.75,
) -> GSTTargetLogQ:
    dataset = ds.dataset(str(seq_path), format="parquet")
    scanner = dataset.scanner(columns=["seq"], batch_size=int(scanner_batch_size))
    item_counts: dict[int, int] = {}
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            seq = row.get("seq")
            if not seq:
                continue
            events = _raw_item_events(seq)[-int(max_len) :]
            if len(events) < 2:
                continue
            for item_id, _, _ in events[1:]:
                item_counts[int(item_id)] = item_counts.get(int(item_id), 0) + 1
    return _build_next_item_logq_tensor(item_counts, sampling_power=float(sampling_power))



class GSTTrainDataset(IterableDataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        seq_path: str,
        item_to_sid: dict[int, tuple[int, ...]],
        user_feature_store: UserFeatureStore,
        max_len: int = 100,
        batch_size: int = 2048,
        scanner_batch_size: int | None = None,
        click_action: int = 1,
        exposure_negative_loss_weight: float = 0.2,
        time_gap_bucket_count: int = 64,
        item_logq: torch.Tensor | None = None,
        min_logq: float | None = None,
        negative_sampling_item_ids: torch.Tensor | None = None,
        negative_sampling_probs: torch.Tensor | None = None,
        infonce_num_negatives: int = 0,
    ) -> None:
        super().__init__()
        self.seq_path = str(seq_path)
        self.item_to_sid = item_to_sid
        self.user_feature_store = user_feature_store
        self.max_len = max(1, int(max_len))
        self.batch_size = int(batch_size)
        self.scanner_batch_size = int(scanner_batch_size or batch_size)
        self.click_action = int(click_action)
        self.exposure_negative_loss_weight = float(exposure_negative_loss_weight)
        self.time_gap_bucket_count = max(2, int(time_gap_bucket_count))
        self.infonce_num_negatives = max(0, int(infonce_num_negatives))
        self.negative_item_pool = torch.tensor(
            [int(item_id) for item_id in item_to_sid.keys() if int(item_id) > 0],
            dtype=torch.long,
        )
        self.negative_sampling_item_ids = None
        self.negative_sampling_probs = None
        if negative_sampling_item_ids is not None and negative_sampling_probs is not None:
            self.negative_sampling_item_ids = negative_sampling_item_ids.detach().cpu().to(dtype=torch.long).contiguous()
            self.negative_sampling_probs = negative_sampling_probs.detach().cpu().to(dtype=torch.float32).contiguous()
            if int(self.negative_sampling_item_ids.numel()) != int(self.negative_sampling_probs.numel()):
                raise ValueError("negative_sampling_item_ids and negative_sampling_probs must have the same length.")
            if int(self.negative_sampling_item_ids.numel()) == 0:
                raise ValueError("negative_sampling_item_ids must not be empty when provided.")
        if (item_logq is None) != (min_logq is None):
            raise ValueError("item_logq and min_logq must be provided together.")
        self.item_logq = None
        self.min_logq = None
        if item_logq is not None:
            self.item_logq = item_logq.detach().cpu().to(dtype=torch.float32).contiguous()
            self.min_logq = float(min_logq)

    def _add_positive_logq(self, sample: dict[str, torch.Tensor]) -> None:
        if self.item_logq is None or self.min_logq is None:
            return
        sample["positive_logq"] = _lookup_item_logq(sample["target_item_ids"], self.item_logq, self.min_logq)

    def _add_batch_negative_pool(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        negative_item_ids, negative_logq = _sample_batch_shared_negatives(
            batch=batch,
            negative_count=self.infonce_num_negatives,
            fallback_item_pool=self.negative_item_pool,
            sampling_item_ids=self.negative_sampling_item_ids,
            sampling_probs=self.negative_sampling_probs,
        )
        return _add_infonce_negative_pool(
            batch=batch,
            negative_item_ids=negative_item_ids,
            negative_logq=negative_logq,
            item_logq=self.item_logq,
            min_logq=self.min_logq,
        )

    def _iter_rows(self) -> Iterable[dict[str, torch.Tensor]]:
        dataset = ds.dataset(self.seq_path, format="parquet")
        scanner = dataset.scanner(columns=["user_id", "seq"], batch_size=self.scanner_batch_size)
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        num_workers = 1 if worker is None else worker.num_workers

        sample_buffer: list[dict[str, torch.Tensor]] = []
        for batch_idx, batch in enumerate(scanner.to_batches()):
            if batch_idx % num_workers != worker_id:
                continue
            for row in batch.to_pylist():
                user_id = _safe_int(row.get("user_id"))
                seq = row.get("seq")
                if user_id is None or not seq:
                    continue
                events = filter_events_with_sid(seq=seq, item_to_sid=self.item_to_sid)
                if len(events) < 2:
                    continue
                sample = _build_gst_training_sample(
                    user_id=int(user_id),
                    events=events,
                    user_feature_store=self.user_feature_store,
                    max_len=self.max_len,
                    time_gap_bucket_count=self.time_gap_bucket_count,
                    click_action=self.click_action,
                    exposure_negative_loss_weight=self.exposure_negative_loss_weight,
                )
                if sample is None:
                    continue
                self._add_positive_logq(sample)
                sample_buffer.append(sample)
                while len(sample_buffer) >= self.batch_size:
                    yield self._add_batch_negative_pool(_stack_tensor_samples(sample_buffer[: self.batch_size]))
                    sample_buffer = sample_buffer[self.batch_size :]

        if sample_buffer:
            yield self._add_batch_negative_pool(_stack_tensor_samples(sample_buffer))

    def __iter__(self) -> Iterable[dict[str, torch.Tensor]]:
        yield from self._iter_rows()


def _raw_item_events(seq: list[Any]) -> list[tuple[int, int, int]]:
    events: list[tuple[int, int, int]] = []
    for event in seq:
        normalized = _normalize_event(event)
        if normalized is None:
            continue
        item_id, action_type, timestamp = normalized
        if int(item_id) <= 0:
            continue
        events.append((int(item_id), int(action_type), int(timestamp)))
    return events


def _build_item_embedding_training_sample(
    *,
    user_id: int,
    events: list[tuple[int, int, int]],
    user_feature_store: UserFeatureStore,
    max_len: int,
    time_gap_bucket_count: int,
    click_action: int,
    exposure_negative_loss_weight: float,
) -> dict[str, torch.Tensor] | None:
    if len(events) < 2:
        return None
    events = events[-int(max_len) :]
    if len(events) < 2:
        return None
    dense_history = [
        (int(item_id), tuple(), int(action_type), int(timestamp))
        for item_id, action_type, timestamp in events
    ]
    base = _build_gst_input_tensors(
        user_id=int(user_id),
        history_events=dense_history,
        user_feature_store=user_feature_store,
        max_len=int(max_len),
        time_gap_bucket_count=int(time_gap_bucket_count),
    )
    sequence_len = int(max_len)
    target_item_ids = torch.zeros(sequence_len, dtype=torch.long)
    target_loss_weights = torch.zeros(sequence_len, dtype=torch.float32)
    loss_mask = torch.zeros(sequence_len, dtype=torch.bool)
    for position_idx in range(len(events) - 1):
        target_item_id, target_action, _ = events[position_idx + 1]
        target_item_ids[position_idx] = int(target_item_id)
        target_loss_weights[position_idx] = 1.0 if int(target_action) == int(click_action) else float(exposure_negative_loss_weight)
        loss_mask[position_idx] = True
    if not bool(loss_mask.any()):
        return None
    base["target_item_ids"] = target_item_ids
    base["target_loss_weights"] = target_loss_weights
    base["loss_mask"] = loss_mask
    return base



class ItemEmbeddingTrainDataset(IterableDataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        *,
        seq_path: str | Path,
        item_ids: list[int] | tuple[int, ...],
        user_feature_store: UserFeatureStore,
        max_len: int = 100,
        batch_size: int = 2048,
        scanner_batch_size: int | None = None,
        click_action: int = 1,
        exposure_negative_loss_weight: float = 0.2,
        time_gap_bucket_count: int = 64,
        item_logq: torch.Tensor | None = None,
        min_logq: float | None = None,
        negative_sampling_item_ids: torch.Tensor | None = None,
        negative_sampling_probs: torch.Tensor | None = None,
        num_negatives: int = 4096,
    ) -> None:
        super().__init__()
        self.seq_path = str(seq_path)
        self.user_feature_store = user_feature_store
        self.max_len = max(1, int(max_len))
        self.batch_size = max(1, int(batch_size))
        self.scanner_batch_size = int(scanner_batch_size or batch_size)
        self.click_action = int(click_action)
        self.exposure_negative_loss_weight = float(exposure_negative_loss_weight)
        self.time_gap_bucket_count = max(2, int(time_gap_bucket_count))
        self.num_negatives = max(0, int(num_negatives))
        self.negative_item_pool = torch.tensor(
            sorted({int(item_id) for item_id in item_ids if int(item_id) > 0}),
            dtype=torch.long,
        )
        if int(self.negative_item_pool.numel()) == 0:
            raise ValueError("ItemEmbeddingTrainDataset requires a non-empty item_ids pool.")
        self.negative_sampling_item_ids = None
        self.negative_sampling_probs = None
        if negative_sampling_item_ids is not None and negative_sampling_probs is not None:
            self.negative_sampling_item_ids = negative_sampling_item_ids.detach().cpu().to(dtype=torch.long).contiguous()
            self.negative_sampling_probs = negative_sampling_probs.detach().cpu().to(dtype=torch.float32).contiguous()
            if int(self.negative_sampling_item_ids.numel()) != int(self.negative_sampling_probs.numel()):
                raise ValueError("negative_sampling_item_ids and negative_sampling_probs must have the same length.")
            if int(self.negative_sampling_item_ids.numel()) == 0:
                raise ValueError("negative_sampling_item_ids must not be empty when provided.")
        if (item_logq is None) != (min_logq is None):
            raise ValueError("item_logq and min_logq must be provided together.")
        self.item_logq = None
        self.min_logq = None
        if item_logq is not None:
            self.item_logq = item_logq.detach().cpu().to(dtype=torch.float32).contiguous()
            self.min_logq = float(min_logq)

    def _add_positive_logq(self, sample: dict[str, torch.Tensor]) -> None:
        if self.item_logq is None or self.min_logq is None:
            return
        sample["positive_logq"] = _lookup_item_logq(sample["target_item_ids"], self.item_logq, self.min_logq)

    def _add_batch_negative_pool(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        negative_item_ids, negative_logq = _sample_batch_shared_negatives(
            batch=batch,
            negative_count=self.num_negatives,
            fallback_item_pool=self.negative_item_pool,
            sampling_item_ids=self.negative_sampling_item_ids,
            sampling_probs=self.negative_sampling_probs,
        )
        return _add_infonce_negative_pool(
            batch=batch,
            negative_item_ids=negative_item_ids,
            negative_logq=negative_logq,
            item_logq=self.item_logq,
            min_logq=self.min_logq,
        )

    def _iter_rows(self) -> Iterable[dict[str, torch.Tensor]]:
        dataset = ds.dataset(self.seq_path, format="parquet")
        scanner = dataset.scanner(columns=["user_id", "seq"], batch_size=self.scanner_batch_size)
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        num_workers = 1 if worker is None else worker.num_workers

        sample_buffer: list[dict[str, torch.Tensor]] = []
        for batch_idx, batch in enumerate(scanner.to_batches()):
            if batch_idx % num_workers != worker_id:
                continue
            for row in batch.to_pylist():
                user_id = _safe_int(row.get("user_id"))
                seq = row.get("seq")
                if user_id is None or not seq:
                    continue
                events = _raw_item_events(seq)
                if len(events) < 2:
                    continue
                sample = _build_item_embedding_training_sample(
                    user_id=int(user_id),
                    events=events,
                    user_feature_store=self.user_feature_store,
                    max_len=self.max_len,
                    time_gap_bucket_count=self.time_gap_bucket_count,
                    click_action=self.click_action,
                    exposure_negative_loss_weight=self.exposure_negative_loss_weight,
                )
                if sample is None:
                    continue
                self._add_positive_logq(sample)
                sample_buffer.append(sample)
                while len(sample_buffer) >= self.batch_size:
                    yield self._add_batch_negative_pool(_stack_tensor_samples(sample_buffer[: self.batch_size]))
                    sample_buffer = sample_buffer[self.batch_size :]

        if sample_buffer:
            yield self._add_batch_negative_pool(_stack_tensor_samples(sample_buffer))

    def __iter__(self) -> Iterable[dict[str, torch.Tensor]]:
        yield from self._iter_rows()


def _build_encoder_decoder_training_tensor_sample(
    *,
    user_id: int,
    history_action_types: torch.Tensor,
    history_sid_values: torch.Tensor,
    target_item_id: int,
    target_sid_values: torch.Tensor,
    user_feature_store: UserFeatureStore,
    token_layout: SidTokenLayout,
    max_len: int,
    token_seq_len: int,
    sid_token_offsets: torch.Tensor,
    sid_value_max: torch.Tensor,
    click_action: int,
) -> dict[str, torch.Tensor] | None:
    encoder_tensors = _build_encoder_token_tensors(
        history_action_types=history_action_types,
        history_sid_values=history_sid_values,
        token_layout=token_layout,
        max_len=int(max_len),
        token_seq_len=int(token_seq_len),
        sid_token_offsets=sid_token_offsets,
        sid_value_max=sid_value_max,
    )
    if encoder_tensors is None:
        return None
    encoder_tokens, encoder_mask = encoder_tensors
    decoder_input_tokens, decoder_input_mask, decoder_target_tokens, decoder_loss_mask = (
        _build_encoder_decoder_target_tensors(
            target_sid_values=target_sid_values,
            token_layout=token_layout,
            click_action=int(click_action),
            sid_token_offsets=sid_token_offsets,
            sid_value_max=sid_value_max,
        )
    )
    user_sparse, user_array, user_array_mask = user_feature_store.encode_user_features(int(user_id))
    return {
        "encoder_tokens": encoder_tokens,
        "encoder_mask": encoder_mask,
        "decoder_input_tokens": decoder_input_tokens,
        "decoder_input_mask": decoder_input_mask,
        "decoder_target_tokens": decoder_target_tokens,
        "decoder_loss_mask": decoder_loss_mask,
        "user_sparse": user_sparse,
        "user_array": user_array,
        "user_array_mask": user_array_mask,
        "user_id": torch.tensor(int(user_id), dtype=torch.long),
        "target_item_id": torch.tensor(int(target_item_id), dtype=torch.long),
    }


class EncoderDecoderEvalDataset(IterableDataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        *,
        seq_path: str | Path,
        item_to_sid: dict[int, tuple[int, ...]],
        token_layout: SidTokenLayout,
        user_feature_store: UserFeatureStore,
        max_seq_len: int = 256,
        max_len: int | None = None,
        batch_size: int = 2048,
        scanner_batch_size: int | None = None,
        click_action: int = 1,
    ) -> None:
        super().__init__()
        self.seq_path = str(seq_path)
        self.item_to_sid = item_to_sid
        self.token_layout = token_layout
        self.user_feature_store = user_feature_store
        resolved_len, resolved_token_len = resolve_sequence_and_token_lengths(
            token_layout=token_layout,
            max_len=max_len,
            max_seq_len=max_seq_len,
        )
        self.max_len = int(resolved_len)
        self.token_seq_len = int(resolved_token_len)
        self.batch_size = int(batch_size)
        self.scanner_batch_size = int(scanner_batch_size or batch_size)
        self.click_action = int(click_action)
        self.sid_tensors = SidTensorLookup(item_to_sid)
        self.sid_token_offsets = torch.tensor(token_layout.sid_level_offsets, dtype=torch.long)
        self.sid_value_max = torch.tensor([int(size) - 2 for size in token_layout.sid_vocab_sizes], dtype=torch.long)

    def _build_sample(
        self,
        *,
        user_id: int,
        history_events: list[tuple[int, tuple[int, ...], int, int]],
        target_item_id: int,
    ) -> dict[str, torch.Tensor] | None:
        if not history_events:
            return None
        history_item_ids = torch.tensor([int(event[0]) for event in history_events], dtype=torch.long)
        history_action_types = torch.tensor([int(event[2]) for event in history_events], dtype=torch.long)
        history_tensors = self.sid_tensors.history_action_sid_tensors(
            history_item_ids=history_item_ids,
            history_action_types=history_action_types,
        )
        if history_tensors is None:
            return None
        history_action_tensor, history_sid_tensor = history_tensors
        encoder_tensors = _build_encoder_token_tensors(
            history_action_types=history_action_tensor,
            history_sid_values=history_sid_tensor,
            token_layout=self.token_layout,
            max_len=self.max_len,
            token_seq_len=self.token_seq_len,
            sid_token_offsets=self.sid_token_offsets,
            sid_value_max=self.sid_value_max,
        )
        if encoder_tensors is None:
            return None
        encoder_tokens, encoder_mask = encoder_tensors
        user_sparse, user_array, user_array_mask = self.user_feature_store.encode_user_features(int(user_id))
        return {
            "encoder_tokens": encoder_tokens,
            "encoder_mask": encoder_mask,
            "user_sparse": user_sparse,
            "user_array": user_array,
            "user_array_mask": user_array_mask,
            "user_id": torch.tensor(int(user_id), dtype=torch.long),
            "target_item_id": torch.tensor(int(target_item_id), dtype=torch.long),
        }

    def _iter_rows(self) -> Iterable[dict[str, torch.Tensor]]:
        dataset = ds.dataset(self.seq_path, format="parquet")
        scanner = dataset.scanner(columns=["user_id", "seq"], batch_size=self.scanner_batch_size)
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        num_workers = 1 if worker is None else worker.num_workers

        sample_buffer: list[dict[str, torch.Tensor]] = []
        for batch_idx, batch in enumerate(scanner.to_batches()):
            if batch_idx % num_workers != worker_id:
                continue
            for row in batch.to_pylist():
                user_id = _safe_int(row.get("user_id"))
                seq = row.get("seq")
                if user_id is None or not seq:
                    continue
                events = filter_events_with_sid(seq=seq, item_to_sid=self.item_to_sid)
                click_positions = [
                    idx for idx, (_, _, action_type, _) in enumerate(events) if int(action_type) == self.click_action
                ]
                if not click_positions:
                    continue
                target_idx = click_positions[-1]
                history_events = events[:target_idx]
                sample = self._build_sample(
                    user_id=int(user_id),
                    history_events=history_events[-self.max_len :],
                    target_item_id=int(events[target_idx][0]),
                )
                if sample is None:
                    continue
                sample_buffer.append(sample)
                while len(sample_buffer) >= self.batch_size:
                    yield _stack_tensor_samples(sample_buffer[: self.batch_size])
                    sample_buffer = sample_buffer[self.batch_size :]

        if sample_buffer:
            yield _stack_tensor_samples(sample_buffer)

    def __iter__(self) -> Iterable[dict[str, torch.Tensor]]:
        yield from self._iter_rows()


class GSTLastClickEvalDataset(IterableDataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        seq_path: str,
        item_to_sid: dict[int, tuple[int, ...]],
        user_feature_store: UserFeatureStore,
        max_len: int,
        batch_size: int = 2048,
        scanner_batch_size: int | None = None,
        click_action: int = 1,
        time_gap_bucket_count: int = 64,
    ) -> None:
        super().__init__()
        self.seq_path = str(seq_path)
        self.item_to_sid = item_to_sid
        self.user_feature_store = user_feature_store
        self.max_len = max(1, int(max_len))
        self.batch_size = int(batch_size)
        self.scanner_batch_size = int(scanner_batch_size or batch_size)
        self.click_action = int(click_action)
        self.time_gap_bucket_count = max(2, int(time_gap_bucket_count))

    def _iter_rows(self) -> Iterable[dict[str, torch.Tensor]]:
        dataset = ds.dataset(self.seq_path, format="parquet")
        scanner = dataset.scanner(columns=["user_id", "seq"], batch_size=self.scanner_batch_size)
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        num_workers = 1 if worker is None else worker.num_workers

        sample_buffer: list[dict[str, torch.Tensor]] = []
        for batch_idx, batch in enumerate(scanner.to_batches()):
            if batch_idx % num_workers != worker_id:
                continue
            for row in batch.to_pylist():
                user_id = _safe_int(row.get("user_id"))
                seq = row.get("seq")
                if user_id is None or not seq:
                    continue
                events = filter_events_with_sid(seq=seq, item_to_sid=self.item_to_sid)
                if not events:
                    continue
                click_positions = [
                    idx for idx, (_, _, action_type, _) in enumerate(events) if int(action_type) == self.click_action
                ]
                if not click_positions:
                    continue
                target_idx = click_positions[-1]
                target_item_id = int(events[target_idx][0])
                history_events = events[:target_idx]
                sample = _build_gst_eval_sample(
                    user_id=int(user_id),
                    history_events=history_events,
                    target_item_id=int(target_item_id),
                    user_feature_store=self.user_feature_store,
                    max_len=self.max_len,
                    time_gap_bucket_count=self.time_gap_bucket_count,
                )
                if sample is None:
                    continue
                sample_buffer.append(sample)
                while len(sample_buffer) >= self.batch_size:
                    yield _stack_tensor_samples(sample_buffer[: self.batch_size])
                    sample_buffer = sample_buffer[self.batch_size :]

        if sample_buffer:
            yield _stack_tensor_samples(sample_buffer)

    def __iter__(self) -> Iterable[dict[str, torch.Tensor]]:
        yield from self._iter_rows()


class EncoderDecoderTrainDataset(IterableDataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        *,
        seq_path: str | Path,
        item_to_sid: dict[int, tuple[int, ...]],
        token_layout: SidTokenLayout,
        user_feature_store: UserFeatureStore,
        max_seq_len: int = 256,
        max_len: int | None = None,
        batch_size: int = 2048,
        scanner_batch_size: int | None = None,
        click_action: int = 1,
    ) -> None:
        super().__init__()
        self.seq_path = str(seq_path)
        self.item_to_sid = item_to_sid
        self.token_layout = token_layout
        self.user_feature_store = user_feature_store
        resolved_len, resolved_token_len = resolve_sequence_and_token_lengths(
            token_layout=token_layout,
            max_len=max_len,
            max_seq_len=max_seq_len,
        )
        self.max_len = int(resolved_len)
        self.token_seq_len = int(resolved_token_len)
        self.batch_size = int(batch_size)
        self.scanner_batch_size = int(scanner_batch_size or batch_size)
        self.click_action = int(click_action)
        self.sid_tensors = SidTensorLookup(item_to_sid)
        self.sid_token_offsets = torch.tensor(token_layout.sid_level_offsets, dtype=torch.long)
        self.sid_value_max = torch.tensor([int(size) - 2 for size in token_layout.sid_vocab_sizes], dtype=torch.long)

    def _build_sample(
        self,
        *,
        user_id: int,
        history_events: list[tuple[int, tuple[int, ...], int, int]],
        target_item_id: int,
    ) -> dict[str, torch.Tensor] | None:
        if not history_events:
            return None
        history_item_ids = torch.tensor([int(event[0]) for event in history_events], dtype=torch.long)
        history_action_types = torch.tensor([int(event[2]) for event in history_events], dtype=torch.long)
        history_tensors = self.sid_tensors.history_action_sid_tensors(
            history_item_ids=history_item_ids,
            history_action_types=history_action_types,
        )
        target_sid_values = self.sid_tensors.resolve_target(int(target_item_id))
        if history_tensors is None or target_sid_values is None:
            return None
        history_action_tensor, history_sid_tensor = history_tensors
        return _build_encoder_decoder_training_tensor_sample(
            user_id=int(user_id),
            history_action_types=history_action_tensor,
            history_sid_values=history_sid_tensor,
            target_item_id=int(target_item_id),
            target_sid_values=target_sid_values,
            user_feature_store=self.user_feature_store,
            token_layout=self.token_layout,
            max_len=self.max_len,
            token_seq_len=self.token_seq_len,
            sid_token_offsets=self.sid_token_offsets,
            sid_value_max=self.sid_value_max,
            click_action=self.click_action,
        )

    @staticmethod
    def _train_click_positions(events: list[tuple[int, tuple[int, ...], int, int]], click_action: int) -> list[int]:
        click_positions = [idx for idx, (_, _, action_type, _) in enumerate(events) if int(action_type) == int(click_action)]
        return click_positions[:-1]

    def _iter_rows(self) -> Iterable[dict[str, torch.Tensor]]:
        dataset = ds.dataset(self.seq_path, format="parquet")
        scanner = dataset.scanner(columns=["user_id", "seq"], batch_size=self.scanner_batch_size)
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        num_workers = 1 if worker is None else worker.num_workers

        sample_buffer: list[dict[str, torch.Tensor]] = []
        for batch_idx, batch in enumerate(scanner.to_batches()):
            if batch_idx % num_workers != worker_id:
                continue
            for row in batch.to_pylist():
                user_id = _safe_int(row.get("user_id"))
                seq = row.get("seq")
                if user_id is None or not seq:
                    continue
                events = filter_events_with_sid(seq=seq, item_to_sid=self.item_to_sid)
                train_click_positions = self._train_click_positions(events=events, click_action=self.click_action)
                if not train_click_positions:
                    continue
                for click_pos in train_click_positions:
                    history_events = events[:click_pos]
                    if not history_events:
                        continue
                    sample = self._build_sample(
                        user_id=int(user_id),
                        history_events=history_events[-self.max_len :],
                        target_item_id=int(events[click_pos][0]),
                    )
                    if sample is None:
                        continue
                    sample_buffer.append(sample)
                    while len(sample_buffer) >= self.batch_size:
                        yield _stack_tensor_samples(sample_buffer[: self.batch_size])
                        sample_buffer = sample_buffer[self.batch_size :]

        if sample_buffer:
            yield _stack_tensor_samples(sample_buffer)

    def __iter__(self) -> Iterable[dict[str, torch.Tensor]]:
        yield from self._iter_rows()

def identity_collate(batch: Any) -> dict[str, torch.Tensor]:
    if isinstance(batch, list):
        return batch[0]
    return batch
