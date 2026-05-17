from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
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
class LogQ:
    item_logq: torch.Tensor
    min_logq: float
    supervised_position_count: int
    unique_item_count: int
    sampling_item_ids: torch.Tensor
    sampling_probs: torch.Tensor
    sampling_power: float


@dataclass(frozen=True, slots=True)
class LogQBuildResult:
    logq: LogQ
    item_hotness: torch.Tensor



class UserFeatureStore:
    def __init__(
        self,
        sparse_feature_ids: tuple[str, ...],
        array_feature_ids: tuple[str, ...],
        array_max_len: int,
        tensor_by_user: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        self.sparse_feature_ids = sparse_feature_ids
        self.array_feature_ids = array_feature_ids
        self.array_max_len = max(1, int(array_max_len))
        self._tensor_by_user = tensor_by_user or {}
        self._empty_tensors = self._encode_values(
            tuple(0 for _ in self.sparse_feature_ids),
            tuple(tuple() for _ in self.array_feature_ids),
        )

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

        tensor_by_user: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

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

                tensor_by_user[int(user_id)] = cls._encode_feature_tensors(
                    sparse_values=tuple(sparse_values),
                    array_values=tuple(array_values),
                    array_feature_count=len(array_ids),
                    array_max_len=int(array_max_len),
                )

        return cls(
            sparse_feature_ids=sparse_ids,
            array_feature_ids=array_ids,
            array_max_len=int(array_max_len),
            tensor_by_user=tensor_by_user,
        )

    @property
    def sparse_feature_count(self) -> int:
        return len(self.sparse_feature_ids)

    @property
    def array_feature_count(self) -> int:
        return len(self.array_feature_ids)

    @staticmethod
    def _encode_feature_tensors(
        *,
        sparse_values: tuple[int, ...],
        array_values: tuple[tuple[int, ...], ...],
        array_feature_count: int,
        array_max_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sparse_tensor = torch.tensor(sparse_values, dtype=torch.long)
        array_tensor = torch.zeros((int(array_feature_count), int(array_max_len)), dtype=torch.long)
        array_mask = torch.zeros((int(array_feature_count), int(array_max_len)), dtype=torch.bool)
        for feat_idx, values in enumerate(array_values):
            if feat_idx >= int(array_feature_count):
                break
            for value_idx, value in enumerate(values[: int(array_max_len)]):
                parsed = _safe_int(value)
                if parsed is None or parsed <= 0:
                    continue
                array_tensor[feat_idx, value_idx] = int(parsed)
                array_mask[feat_idx, value_idx] = True
        return sparse_tensor, array_tensor, array_mask

    def _encode_values(
        self,
        sparse_values: tuple[int, ...],
        array_values: tuple[tuple[int, ...], ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._encode_feature_tensors(
            sparse_values=sparse_values,
            array_values=array_values,
            array_feature_count=len(self.array_feature_ids),
            array_max_len=self.array_max_len,
        )

    def encode_user_features(self, user_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tensors = self._tensor_by_user.get(int(user_id), self._empty_tensors)
        return tensors[0].clone(), tensors[1].clone(), tensors[2].clone()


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


def _timestamp_bucket_id(timestamp: int | None, bucket_count: int) -> tuple[int, int]:
    if timestamp is None or int(timestamp) <= 0:
        return 0, 0
    dt = datetime.fromtimestamp(int(timestamp), tz=timezone.utc)
    return int(dt.hour) + 1, int(dt.weekday()) + 1


def _build_input_tensors(
    *,
    user_id: int,
    history_events: list[tuple[int, tuple[int, ...], int, int | None]],
    user_feature_store: UserFeatureStore,
    max_len: int,
    time_gap_bucket_count: int,
    timestamp_bucket_count: int,
) -> dict[str, torch.Tensor]:
    history_events = history_events[-max_len:]
    sequence_len = int(max_len)

    event_item_ids = torch.zeros(sequence_len, dtype=torch.long)
    event_action_ids = torch.zeros(sequence_len, dtype=torch.long)
    event_time_gap_ids = torch.zeros(sequence_len, dtype=torch.long)
    event_timestamp_ids = torch.zeros(sequence_len, dtype=torch.long)
    event_weekday_ids = torch.zeros(sequence_len, dtype=torch.long)
    event_timestamp_seconds = torch.zeros(sequence_len, dtype=torch.long)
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
        hour_id, weekday_id = _timestamp_bucket_id(timestamp, int(timestamp_bucket_count))
        event_timestamp_ids[event_idx] = int(hour_id)
        event_weekday_ids[event_idx] = int(weekday_id)
        event_timestamp_seconds[event_idx] = 0 if timestamp is None else max(0, int(timestamp))
        event_mask[event_idx] = True
        previous_timestamp = None if timestamp is None else int(timestamp)

    user_sparse, user_array, user_array_mask = user_feature_store.encode_user_features(int(user_id))
    return {
        "event_item_ids": event_item_ids,
        "event_action_ids": event_action_ids,
        "event_time_gap_ids": event_time_gap_ids,
        "event_timestamp_ids": event_timestamp_ids,
        "event_weekday_ids": event_weekday_ids,
        "event_timestamp_seconds": event_timestamp_seconds,
        "token_type_ids": token_type_ids,
        "event_mask": event_mask,
        "user_sparse": user_sparse,
        "user_array": user_array,
        "user_array_mask": user_array_mask,
        "user_id": torch.tensor(int(user_id), dtype=torch.long),
    }


def _build_training_sample(
    *,
    user_id: int,
    events: list[tuple[int, tuple[int, ...], int, int]],
    user_feature_store: UserFeatureStore,
    max_len: int,
    time_gap_bucket_count: int,
    timestamp_bucket_count: int,
    click_action: int,
    exposure_negative_loss_weight: float,
) -> dict[str, torch.Tensor] | None:
    if len(events) < 2:
        return None
    events = events[-max_len:]
    if len(events) < 2:
        return None
    base = _build_input_tensors(
        user_id=int(user_id),
        history_events=events,
        user_feature_store=user_feature_store,
        max_len=int(max_len),
        time_gap_bucket_count=int(time_gap_bucket_count),
        timestamp_bucket_count=int(timestamp_bucket_count),
    )
    sequence_len = int(max_len)
    sid_level_count = len(events[0][1])
    target_item_ids = torch.zeros(sequence_len, dtype=torch.long)
    target_sid_values = torch.zeros((sequence_len, sid_level_count), dtype=torch.long)
    target_loss_weights = torch.zeros(sequence_len, dtype=torch.float32)
    loss_mask = torch.zeros(sequence_len, dtype=torch.bool)

    for position_idx in range(len(events) - 1):
        target_item_id, target_sid, target_action, _ = events[position_idx + 1]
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


def _build_eval_sample(
    *,
    user_id: int,
    history_events: list[tuple[int, tuple[int, ...], int, int | None]],
    target_item_id: int,
    user_feature_store: UserFeatureStore,
    max_len: int,
    time_gap_bucket_count: int,
    timestamp_bucket_count: int,
) -> dict[str, torch.Tensor] | None:
    if not history_events:
        return None
    history_events = history_events[-max_len:]
    if not history_events:
        return None
    base = _build_input_tensors(
        user_id=int(user_id),
        history_events=history_events,
        user_feature_store=user_feature_store,
        max_len=int(max_len),
        time_gap_bucket_count=int(time_gap_bucket_count),
        timestamp_bucket_count=int(timestamp_bucket_count),
    )
    base["target_item_id"] = torch.tensor(int(target_item_id), dtype=torch.long)
    return base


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

    probs = sampling_probs.to(dtype=torch.float32)
    probs = probs / probs.sum()
    indices = torch.multinomial(probs, num_samples=int(negative_count), replacement=True)
    negative_item_ids = sampling_item_ids.index_select(0, indices).to(dtype=torch.long)
    return negative_item_ids, None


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
    if item_logq is not None and min_logq is not None:
        batch["negative_logq"] = _lookup_item_logq(negative_item_ids, item_logq, float(min_logq))
    elif negative_logq is not None:
        batch["negative_logq"] = negative_logq
    return batch


def _hotness_bucket(values: torch.Tensor, bucket_count: int) -> torch.Tensor:
    if int(bucket_count) <= 1:
        return torch.zeros_like(values, dtype=torch.long)
    positive = values.to(dtype=torch.float32).clamp(min=0)
    bucket = torch.floor(torch.log2(positive + 1.0)).to(dtype=torch.long) + 1
    return torch.where(values > 0, bucket.clamp(max=int(bucket_count)), torch.zeros_like(bucket))


def _build_item_logq_tensor(item_frequency: dict[int, int], sampling_power: float = 0.75, hotness_bucket_count: int = 32) -> LogQBuildResult:
    if not item_frequency:
        raise ValueError("Cannot build GST logq from empty item frequency.")
    filtered_frequency = {int(item_id): int(count) for item_id, count in item_frequency.items() if int(item_id) >= 0 and int(count) > 0}
    if not filtered_frequency:
        raise ValueError("Cannot build GST logq from empty positive item frequency.")
    max_item_id = max(max(filtered_frequency), 0)
    power = float(sampling_power)
    sampling_item_ids = torch.tensor(sorted(item_id for item_id in filtered_frequency if item_id > 0), dtype=torch.long)
    if int(sampling_item_ids.numel()) == 0:
        raise ValueError("Cannot build GST sampling distribution without positive item ids.")
    frequency_tensor = torch.tensor([filtered_frequency[int(item_id)] for item_id in sampling_item_ids.tolist()], dtype=torch.float64)
    weight_tensor = frequency_tensor.pow(power)
    sampling_probs = (weight_tensor / weight_tensor.sum()).to(dtype=torch.float32).contiguous()
    log_probs = sampling_probs.to(dtype=torch.float64).log().to(dtype=torch.float32)
    min_logq = float(log_probs.min().item())
    item_logq = torch.full((int(max_item_id) + 1,), float(min_logq), dtype=torch.float32)
    item_logq[sampling_item_ids] = log_probs
    item_hotness = torch.zeros((int(max_item_id) + 1,), dtype=torch.long)
    item_hotness[sampling_item_ids] = _hotness_bucket(frequency_tensor.to(dtype=torch.long), int(hotness_bucket_count))
    logq = LogQ(
        item_logq=item_logq.contiguous(),
        min_logq=float(min_logq),
        supervised_position_count=int(sum(filtered_frequency.values())),
        unique_item_count=int(len(filtered_frequency)),
        sampling_item_ids=sampling_item_ids.contiguous(),
        sampling_probs=sampling_probs,
        sampling_power=float(power),
    )
    return LogQBuildResult(logq=logq, item_hotness=item_hotness.contiguous())


def build_item_logq(
    *,
    seq_path: str | Path,
    max_len: int,
    scanner_batch_size: int = 2048,
    sampling_power: float = 0.75,
    hotness_bucket_count: int = 32,
) -> LogQBuildResult:
    dataset = ds.dataset(str(seq_path), format="parquet")
    scanner = dataset.scanner(columns=["seq"], batch_size=int(scanner_batch_size))
    item_frequency: dict[int, int] = {}
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            seq = row.get("seq")
            if not seq:
                continue
            events = _raw_item_events(seq)[-int(max_len) :]
            for item_id, _, _ in events:
                item_frequency[int(item_id)] = item_frequency.get(int(item_id), 0) + 1
    return _build_item_logq_tensor(
        item_frequency,
        sampling_power=float(sampling_power),
        hotness_bucket_count=int(hotness_bucket_count),
    )


class TrainDataset(IterableDataset[dict[str, torch.Tensor]]):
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
        timestamp_bucket_count: int = 8192,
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
        self.timestamp_bucket_count = max(2, int(timestamp_bucket_count))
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
                sample = _build_training_sample(
                    user_id=int(user_id),
                    events=events,
                    user_feature_store=self.user_feature_store,
                    max_len=self.max_len,
                    time_gap_bucket_count=self.time_gap_bucket_count,
                    timestamp_bucket_count=self.timestamp_bucket_count,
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
    timestamp_bucket_count: int,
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
    base = _build_input_tensors(
        user_id=int(user_id),
        history_events=dense_history,
        user_feature_store=user_feature_store,
        max_len=int(max_len),
        time_gap_bucket_count=int(time_gap_bucket_count),
        timestamp_bucket_count=int(timestamp_bucket_count),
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
        timestamp_bucket_count: int = 8192,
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
        self.timestamp_bucket_count = max(2, int(timestamp_bucket_count))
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
                    timestamp_bucket_count=self.timestamp_bucket_count,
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


class NextItemEvalDataset(IterableDataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        seq_paths: str | Path | list[str | Path] | tuple[str | Path, ...],
        target_seq_path: str | Path,
        item_to_sid: dict[int, tuple[int, ...]],
        user_feature_store: UserFeatureStore,
        max_len: int,
        batch_size: int = 2048,
        scanner_batch_size: int | None = None,
        time_gap_bucket_count: int = 64,
        timestamp_bucket_count: int = 8192,
    ) -> None:
        super().__init__()
        if isinstance(seq_paths, (str, Path)):
            seq_paths = [seq_paths]
        self.seq_paths = [str(path) for path in seq_paths]
        if not self.seq_paths:
            raise ValueError("seq_paths must not be empty.")
        self.target_seq_path = str(target_seq_path)
        self.item_to_sid = item_to_sid
        self.user_feature_store = user_feature_store
        self.max_len = max(1, int(max_len))
        self.batch_size = int(batch_size)
        self.scanner_batch_size = int(scanner_batch_size or batch_size)
        self.time_gap_bucket_count = max(2, int(time_gap_bucket_count))
        self.timestamp_bucket_count = max(2, int(timestamp_bucket_count))

    def _load_targets(self) -> dict[int, int]:
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        num_workers = 1 if worker is None else worker.num_workers
        dataset = ds.dataset(self.target_seq_path, format="parquet")
        scanner = dataset.scanner(columns=["user_id", "seq"], batch_size=self.scanner_batch_size)
        targets: dict[int, int] = {}
        row_idx = 0
        for batch in scanner.to_batches():
            for row in batch.to_pylist():
                if row_idx % num_workers != worker_id:
                    row_idx += 1
                    continue
                row_idx += 1
                user_id = _safe_int(row.get("user_id"))
                seq = row.get("seq")
                if user_id is None or not seq:
                    continue
                events = filter_events_with_sid(seq=seq, item_to_sid=self.item_to_sid)
                if not events:
                    continue
                targets[int(user_id)] = int(events[-1][0])
        return targets

    def _iter_rows(self) -> Iterable[dict[str, torch.Tensor]]:
        targets = self._load_targets()
        if not targets:
            return
        histories: dict[int, list[tuple[int, tuple[int, ...], int, int]]] = {}
        for seq_path in self.seq_paths:
            dataset = ds.dataset(seq_path, format="parquet")
            scanner = dataset.scanner(columns=["user_id", "seq"], batch_size=self.scanner_batch_size)
            for batch in scanner.to_batches():
                for row in batch.to_pylist():
                    user_id = _safe_int(row.get("user_id"))
                    seq = row.get("seq")
                    if user_id is None or int(user_id) not in targets or not seq:
                        continue
                    events = filter_events_with_sid(seq=seq, item_to_sid=self.item_to_sid)
                    if not events:
                        continue
                    history = histories.setdefault(int(user_id), [])
                    history.extend(events)
                    if len(history) > self.max_len:
                        del history[: len(history) - self.max_len]

        sample_buffer: list[dict[str, torch.Tensor]] = []
        for user_id in sorted(targets):
            history_events = histories.get(int(user_id))
            if not history_events:
                continue
            sample = _build_eval_sample(
                user_id=int(user_id),
                history_events=history_events,
                target_item_id=int(targets[int(user_id)]),
                user_feature_store=self.user_feature_store,
                max_len=self.max_len,
                time_gap_bucket_count=self.time_gap_bucket_count,
                timestamp_bucket_count=self.timestamp_bucket_count,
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
