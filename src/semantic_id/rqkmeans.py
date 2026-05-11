from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
import time

import numpy as np
import torch


LOGGER = logging.getLogger(__name__)


def _summarize_code_collisions(codes: np.ndarray) -> dict[str, float | int]:
    if codes.ndim != 2:
        raise ValueError(f"Expected 2D code array, got shape={codes.shape}")
    item_count = int(codes.shape[0])
    if item_count == 0:
        return {
            "item_count": 0,
            "unique_sid_count": 0,
            "collision_count": 0,
            "collision_ratio": 0.0,
            "bucket_mean": 0.0,
            "bucket_median": 0.0,
            "bucket_p95": 0.0,
            "bucket_max": 0,
        }
    row_view = np.ascontiguousarray(codes).view(
        np.dtype((np.void, int(codes.dtype.itemsize * codes.shape[1])))
    )
    _, counts = np.unique(row_view, return_counts=True)
    bucket_sizes = np.sort(counts.astype(np.int64, copy=False))
    unique_sid_count = int(bucket_sizes.shape[0])
    collision_count = int(item_count - unique_sid_count)
    p95_index = max(0, int(0.95 * len(bucket_sizes)) - 1)
    return {
        "item_count": int(item_count),
        "unique_sid_count": int(unique_sid_count),
        "collision_count": int(collision_count),
        "collision_ratio": float(collision_count / item_count),
        "bucket_mean": float(item_count / unique_sid_count),
        "bucket_median": float(bucket_sizes[len(bucket_sizes) // 2]),
        "bucket_p95": float(bucket_sizes[p95_index]),
        "bucket_max": int(bucket_sizes[-1]),
    }


@dataclass(slots=True)
class RqKmeansConfig:
    input_dim: int
    cluster_method: str = "kmeans"
    num_codebooks: int = 3
    codebook_size: tuple[int, ...] = (256, 256, 256)
    max_iter: int = 25
    batch_size: int = 65536
    assignment_batch_size: int = 8192
    init_sample_size: int = 50000
    top_candidates: int = 8
    balance_refine_iters: int = 3
    random_state: int = 42
    device: str = "cuda"
    tol: float = 1e-4


@dataclass(slots=True)
class RqKmeansFitResult:
    codebooks: list[np.ndarray]
    codes: np.ndarray
    reconstruction_mse: float
    level_usage: list[dict[str, float | int]]
    cluster_method: str
    preprocessing_metadata: dict[str, float | int | str | bool]
    transform_arrays: dict[str, np.ndarray]


@dataclass(slots=True)
class LargeBucketReassignResult:
    codes: np.ndarray
    stats: dict[str, object]


def rqkmeans_config_from_dict(
    config_dict: dict[str, object],
    *,
    input_dim: int,
) -> RqKmeansConfig:
    num_codebooks = int(config_dict.get("num_codebooks", len(config_dict.get("codebook_size", [256, 256, 256]))))
    codebook_size_raw = config_dict.get("codebook_size", [256] * num_codebooks)
    codebook_size = tuple(int(value) for value in codebook_size_raw)
    if len(codebook_size) != num_codebooks:
        raise ValueError(
            f"num_codebooks ({num_codebooks}) does not match codebook_size length ({len(codebook_size)})."
        )
    return RqKmeansConfig(
        input_dim=int(input_dim),
        cluster_method=str(config_dict.get("cluster_method", "kmeans")).strip().lower(),
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
        max_iter=int(config_dict.get("max_iter", 25)),
        batch_size=int(config_dict.get("batch_size", 65536)),
        assignment_batch_size=int(config_dict.get("assignment_batch_size", 8192)),
        init_sample_size=int(config_dict.get("init_sample_size", 50000)),
        top_candidates=int(config_dict.get("top_candidates", 8)),
        balance_refine_iters=int(config_dict.get("balance_refine_iters", 3)),
        random_state=int(config_dict.get("random_state", 42)),
        device=str(config_dict.get("device", "cuda")),
        tol=float(config_dict.get("tol", 1e-4)),
    )


def _resolve_torch_device(device_name: str) -> torch.device:
    if str(device_name).startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_name)
    return torch.device("cpu")


def _as_numpy_float32(embeddings: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(embeddings, torch.Tensor):
        array = embeddings.detach().cpu().numpy()
    else:
        array = np.asarray(embeddings)
    if array.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape={array.shape}")
    return np.asarray(array, dtype=np.float32, order="C")


def _squared_l2_topk(
    data: np.ndarray,
    centers: np.ndarray,
    *,
    topk: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    if topk <= 0:
        raise ValueError(f"topk must be > 0, got {topk}")
    if data.shape[1] != centers.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: data_dim={data.shape[1]} center_dim={centers.shape[1]}"
        )
    center_tensor = torch.from_numpy(centers).to(device=device, dtype=torch.float32)
    center_sq = (center_tensor * center_tensor).sum(dim=1)

    distance_chunks: list[np.ndarray] = []
    index_chunks: list[np.ndarray] = []
    for start in range(0, data.shape[0], int(batch_size)):
        end = min(start + int(batch_size), data.shape[0])
        batch_tensor = torch.from_numpy(data[start:end]).to(device=device, dtype=torch.float32)
        batch_sq = (batch_tensor * batch_tensor).sum(dim=1, keepdim=True)
        distances = batch_sq + center_sq.unsqueeze(0) - 2.0 * torch.matmul(batch_tensor, center_tensor.T)
        top_distances, top_indices = torch.topk(distances, k=min(int(topk), int(centers.shape[0])), dim=1, largest=False)
        distance_chunks.append(top_distances.detach().cpu().numpy().astype(np.float32, copy=False))
        index_chunks.append(top_indices.detach().cpu().numpy().astype(np.int32, copy=False))
    return np.concatenate(distance_chunks, axis=0), np.concatenate(index_chunks, axis=0)


def _topk_indices(
    data: np.ndarray,
    centers: np.ndarray,
    *,
    topk: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if topk <= 0:
        raise ValueError(f"topk must be > 0, got {topk}")
    if data.shape[1] != centers.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: data_dim={data.shape[1]} center_dim={centers.shape[1]}"
        )
    center_tensor = torch.from_numpy(centers).to(device=device, dtype=torch.float32)
    center_sq = (center_tensor * center_tensor).sum(dim=1)
    index_chunks: list[np.ndarray] = []
    for start in range(0, data.shape[0], int(batch_size)):
        end = min(start + int(batch_size), data.shape[0])
        batch_tensor = torch.from_numpy(data[start:end]).to(device=device, dtype=torch.float32)
        batch_sq = (batch_tensor * batch_tensor).sum(dim=1, keepdim=True)
        distances = batch_sq + center_sq.unsqueeze(0) - 2.0 * torch.matmul(batch_tensor, center_tensor.T)
        top_indices = torch.topk(
            distances,
            k=min(int(topk), int(centers.shape[0])),
            dim=1,
            largest=False,
        ).indices
        index_chunks.append(top_indices.detach().cpu().numpy().astype(np.int32, copy=False))
    return np.concatenate(index_chunks, axis=0)


def _topk_priority_and_indices(
    data: np.ndarray,
    centers: np.ndarray,
    *,
    topk: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    if topk <= 0:
        raise ValueError(f"topk must be > 0, got {topk}")
    if data.shape[1] != centers.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: data_dim={data.shape[1]} center_dim={centers.shape[1]}"
        )
    center_tensor = torch.from_numpy(centers).to(device=device, dtype=torch.float32)
    center_sq = (center_tensor * center_tensor).sum(dim=1)
    priority_chunks: list[np.ndarray] = []
    index_chunks: list[np.ndarray] = []
    for start in range(0, data.shape[0], int(batch_size)):
        end = min(start + int(batch_size), data.shape[0])
        batch_tensor = torch.from_numpy(data[start:end]).to(device=device, dtype=torch.float32)
        batch_sq = (batch_tensor * batch_tensor).sum(dim=1, keepdim=True)
        distances = batch_sq + center_sq.unsqueeze(0) - 2.0 * torch.matmul(batch_tensor, center_tensor.T)
        top_distances, top_indices = torch.topk(
            distances,
            k=min(int(topk), int(centers.shape[0])),
            dim=1,
            largest=False,
        )
        if int(top_distances.shape[1]) >= 2:
            priority = top_distances[:, 1] - top_distances[:, 0]
        else:
            priority = -top_distances[:, 0]
        priority_chunks.append(priority.detach().cpu().numpy().astype(np.float32, copy=False))
        index_chunks.append(top_indices.detach().cpu().numpy().astype(np.int32, copy=False))
    return np.concatenate(priority_chunks, axis=0), np.concatenate(index_chunks, axis=0)


def _assign_nearest(
    data: np.ndarray,
    centers: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    indices = _topk_indices(
        data=data,
        centers=centers,
        topk=1,
        batch_size=int(batch_size),
        device=device,
    )
    return indices[:, 0].astype(np.int32, copy=False)


def _encode_code_keys(codes: np.ndarray, codebook_size: Sequence[int]) -> np.ndarray:
    if codes.ndim != 2:
        raise ValueError(f"Expected 2D code array, got shape={codes.shape}")
    if len(codebook_size) != int(codes.shape[1]):
        raise ValueError(
            f"codebook_size length ({len(codebook_size)}) does not match code levels ({codes.shape[1]})."
        )
    max_key = 1
    for size in codebook_size:
        max_key *= int(size)
        if max_key > np.iinfo(np.uint64).max:
            raise ValueError("Codebook Cartesian product is too large for uint64 SID key encoding.")
    keys = np.zeros(int(codes.shape[0]), dtype=np.uint64)
    for level_idx, size in enumerate(codebook_size):
        level_values = np.asarray(codes[:, level_idx], dtype=np.int64)
        if bool((level_values < 0).any()) or bool((level_values >= int(size)).any()):
            raise ValueError(
                f"Code values out of range at level {level_idx + 1}: expected [0, {int(size) - 1}]."
            )
        keys = keys * np.uint64(int(size)) + level_values.astype(np.uint64, copy=False)
    return keys


def _collect_bucket_ranges(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if keys.ndim != 1:
        raise ValueError(f"Expected 1D key array, got shape={keys.shape}")
    if int(keys.shape[0]) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    order = np.argsort(keys, kind="mergesort").astype(np.int64, copy=False)
    sorted_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1].astype(np.int64, copy=False)
    ends = np.r_[starts[1:], int(keys.shape[0])].astype(np.int64, copy=False)
    return order, starts, ends


def _collect_collision_ranges(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order, starts, ends = _collect_bucket_ranges(keys)
    collision_mask = (ends - starts) > 1
    return order, starts[collision_mask], ends[collision_mask]


def _squared_l2_topk_torch(
    data: torch.Tensor,
    centers: torch.Tensor,
    *,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    center_sq = (centers * centers).sum(dim=1)
    data_sq = (data * data).sum(dim=1, keepdim=True)
    distances = data_sq + center_sq.unsqueeze(0) - 2.0 * torch.matmul(data, centers.T)
    return torch.topk(distances, k=min(int(topk), int(centers.shape[0])), dim=1, largest=False)


def _beam_candidate_rqkmeans_codes(
    data: np.ndarray,
    codebooks: Sequence[np.ndarray],
    *,
    beam_width: int,
    batch_size: int,
    device: torch.device,
    logger: logging.Logger,
    log_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if int(beam_width) <= 0:
        raise ValueError(f"beam_width must be > 0, got {beam_width}")
    if not codebooks:
        raise ValueError("codebooks must not be empty.")
    codebook_tensors = [
        torch.from_numpy(np.asarray(codebook, dtype=np.float32)).to(device=device, dtype=torch.float32)
        for codebook in codebooks
    ]
    item_count = int(data.shape[0])
    level_count = len(codebook_tensors)
    output_codes = np.empty((item_count, int(beam_width), level_count), dtype=np.int32)
    output_costs = np.empty((item_count, int(beam_width)), dtype=np.float32)

    batch_size = max(1, int(batch_size))
    started_at = time.perf_counter()
    for start in range(0, item_count, batch_size):
        end = min(start + batch_size, item_count)
        inputs = torch.from_numpy(data[start:end]).to(device=device, dtype=torch.float32)
        residuals = inputs.unsqueeze(1)
        costs = torch.zeros((inputs.shape[0], 1), device=device, dtype=torch.float32)
        sid_sequences = torch.empty((inputs.shape[0], 1, 0), device=device, dtype=torch.long)

        for codebook in codebook_tensors:
            current_batch, beam_count, embedding_dim = residuals.shape
            flat_residuals = residuals.reshape(current_batch * beam_count, embedding_dim)
            top_costs, top_indices = _squared_l2_topk_torch(
                flat_residuals,
                codebook,
                topk=int(beam_width),
            )
            topk = int(top_indices.shape[1])
            expanded_costs = costs.unsqueeze(-1) + top_costs.reshape(current_batch, beam_count, topk)
            selected_codes = codebook[top_indices.reshape(-1)].reshape(
                current_batch,
                beam_count,
                topk,
                embedding_dim,
            )
            expanded_residuals = residuals.unsqueeze(2) - selected_codes
            expanded_indices = top_indices.reshape(current_batch, beam_count, topk)
            if sid_sequences.shape[-1] == 0:
                expanded_sid = expanded_indices.unsqueeze(-1)
            else:
                expanded_sid = torch.cat(
                    [
                        sid_sequences.unsqueeze(2).expand(-1, -1, topk, -1),
                        expanded_indices.unsqueeze(-1),
                    ],
                    dim=-1,
                )

            flat_costs = expanded_costs.reshape(current_batch, -1)
            prune_k = min(int(beam_width), int(flat_costs.shape[1]))
            costs, prune_indices = torch.topk(flat_costs, k=prune_k, dim=-1, largest=False)

            flat_residuals_after = expanded_residuals.reshape(current_batch, -1, embedding_dim)
            residuals = flat_residuals_after.gather(
                1,
                prune_indices.unsqueeze(-1).expand(-1, -1, embedding_dim),
            )
            flat_sid = expanded_sid.reshape(current_batch, -1, expanded_sid.shape[-1])
            sid_sequences = flat_sid.gather(1, prune_indices.unsqueeze(-1).expand(-1, -1, flat_sid.shape[-1]))

        actual_beam = int(sid_sequences.shape[1])
        output_codes[start:end, :actual_beam] = sid_sequences.detach().cpu().numpy().astype(np.int32, copy=False)
        output_costs[start:end, :actual_beam] = costs.detach().cpu().numpy().astype(np.float32, copy=False)
        if actual_beam < int(beam_width):
            output_codes[start:end, actual_beam:] = output_codes[start:end, actual_beam - 1 : actual_beam]
            output_costs[start:end, actual_beam:] = output_costs[start:end, actual_beam - 1 : actual_beam]
        if log_progress and (start == 0 or end == item_count or end % max(batch_size * 20, batch_size) == 0):
            logger.info(
                "RQ-KMeans collision candidate search: processed=%d/%d beam_width=%d elapsed=%.2fs",
                int(end),
                int(item_count),
                int(beam_width),
                time.perf_counter() - started_at,
            )
    return output_codes, output_costs


def reassign_large_bucket_rqkmeans_codes(
    embeddings: torch.Tensor | np.ndarray,
    *,
    item_ids: Sequence[int],
    codebooks: Sequence[np.ndarray],
    codes: np.ndarray,
    codebook_size: Sequence[int],
    max_bucket_size: int = 32,
    beam_width: int = 32,
    batch_size: int = 1024,
    fallback_collision_ratio: float = 0.20,
    device: str = "cuda",
    logger: logging.Logger | None = None,
) -> LargeBucketReassignResult:
    logger = logger or LOGGER
    data = _as_numpy_float32(embeddings)
    codes_array = np.asarray(codes, dtype=np.int32)
    if codes_array.ndim != 2:
        raise ValueError(f"Expected 2D codes array, got shape={codes_array.shape}")
    if int(data.shape[0]) != int(codes_array.shape[0]):
        raise ValueError(f"Embedding/code row mismatch: embeddings={data.shape[0]} codes={codes_array.shape[0]}")
    if len(item_ids) != int(codes_array.shape[0]):
        raise ValueError(f"item_ids/code row mismatch: item_ids={len(item_ids)} codes={codes_array.shape[0]}")
    if len(codebooks) != int(codes_array.shape[1]):
        raise ValueError(f"codebooks/code level mismatch: codebooks={len(codebooks)} levels={codes_array.shape[1]}")
    if len(codebook_size) != int(codes_array.shape[1]):
        raise ValueError(f"codebook_size/code level mismatch: codebook_size={len(codebook_size)} levels={codes_array.shape[1]}")

    started_at = time.perf_counter()
    max_bucket_size = max(1, int(max_bucket_size))
    beam_width = max(1, int(beam_width))
    batch_size = max(1, int(batch_size))
    level_count = int(codes_array.shape[1])
    torch_device = _resolve_torch_device(device)
    output_codes = codes_array.copy()
    initial_stats = _summarize_code_collisions(output_codes)

    codebook_arrays = [np.asarray(codebook, dtype=np.float32) for codebook in codebooks]
    codebook_tensors = [torch.from_numpy(codebook).to(device=torch_device, dtype=torch.float32) for codebook in codebook_arrays]
    item_id_array = np.asarray([int(item_id) for item_id in item_ids], dtype=np.int64)

    def _overflow_rows_for_codes(current_codes: np.ndarray) -> tuple[np.ndarray, int, int, dict[int, int]]:
        keys = _encode_code_keys(current_codes, codebook_size)
        order, starts, ends = _collect_bucket_ranges(keys)
        bucket_lengths = (ends - starts).astype(np.int64, copy=False)
        large_bucket_indices = np.nonzero(bucket_lengths > max_bucket_size)[0].astype(np.int64, copy=False)
        move_rows: list[np.ndarray] = []
        for bucket_idx in large_bucket_indices.tolist():
            bucket_start = int(starts[int(bucket_idx)])
            bucket_end = int(ends[int(bucket_idx)])
            bucket_rows = order[bucket_start:bucket_end]
            bucket_data = data[bucket_rows]
            centroid = np.mean(bucket_data.astype(np.float64), axis=0, dtype=np.float64).astype(np.float32, copy=False)
            distances = np.sum((bucket_data - centroid[None, :]).astype(np.float32) ** 2, axis=1)
            local_order = np.lexsort((item_id_array[bucket_rows], distances))
            keep_local = local_order[:max_bucket_size]
            keep_mask = np.zeros(int(bucket_rows.shape[0]), dtype=np.bool_)
            keep_mask[keep_local] = True
            move_rows.append(bucket_rows[~keep_mask])
        if move_rows:
            overflow_rows = np.concatenate(move_rows).astype(np.int64, copy=False)
        else:
            overflow_rows = np.empty(0, dtype=np.int64)
        bucket_counts = {int(key): int(count) for key, count in zip(keys[order[starts]], bucket_lengths)}
        for row_idx in overflow_rows.tolist():
            row_key = int(keys[int(row_idx)])
            bucket_counts[row_key] = bucket_counts.get(row_key, 0) - 1
        overflow_item_count = int(np.sum(bucket_lengths[large_bucket_indices] - max_bucket_size))
        return overflow_rows, int(large_bucket_indices.shape[0]), overflow_item_count, bucket_counts

    def _encode_candidate_keys_torch(candidate_codes_tensor: torch.Tensor) -> torch.Tensor:
        candidate_keys_tensor = torch.zeros(
            candidate_codes_tensor.shape[:-1],
            device=candidate_codes_tensor.device,
            dtype=torch.long,
        )
        for level_idx, size in enumerate(codebook_size):
            candidate_keys_tensor = candidate_keys_tensor * int(size) + candidate_codes_tensor[..., level_idx].to(torch.long)
        return candidate_keys_tensor

    def _suffix_residual(batch_rows: np.ndarray, fixed_prefix_levels: int, current_codes: np.ndarray) -> np.ndarray:
        residual = data[batch_rows].copy()
        for level_idx in range(fixed_prefix_levels):
            residual -= codebook_arrays[level_idx][current_codes[batch_rows, level_idx]]
        return residual.astype(np.float32, copy=False)

    def _run_suffix_pass(current_codes: np.ndarray, *, fixed_prefix_levels: int, pass_name: str) -> tuple[np.ndarray, dict[str, object]]:
        fixed_prefix_levels = min(max(0, int(fixed_prefix_levels)), level_count - 1)
        overflow_rows, large_bucket_count, overflow_item_count, bucket_counts = _overflow_rows_for_codes(current_codes)
        before_stats = _summarize_code_collisions(current_codes)
        if int(overflow_rows.shape[0]) == 0 or beam_width <= 1:
            return current_codes.copy(), {
                "pass": pass_name,
                "fixed_prefix_levels": int(fixed_prefix_levels),
                "large_bucket_count": int(large_bucket_count),
                "overflow_item_count": int(overflow_item_count),
                "reassigned_item_count": 0,
                "unresolved_item_count": int(overflow_rows.shape[0]),
                "assigned_to_unused_sid_count": 0,
                "before_collision_ratio": float(before_stats["collision_ratio"]),
                "after_collision_ratio": float(before_stats["collision_ratio"]),
                "before_bucket_max": int(before_stats["bucket_max"]),
                "after_bucket_max": int(before_stats["bucket_max"]),
                "elapsed_sec": 0.0,
            }

        pass_started_at = time.perf_counter()
        updated_codes = current_codes.copy()
        used_keys = {key for key, count in bucket_counts.items() if count > 0}
        used_keys_tensor = torch.from_numpy(np.asarray(sorted(used_keys), dtype=np.int64)).to(device=torch_device, dtype=torch.long)
        suffix_codebooks = codebook_arrays[fixed_prefix_levels:]

        reassigned_item_count = 0
        assigned_to_unused_sid_count = 0
        unresolved_item_count = 0
        processed_count = 0
        for start in range(0, int(overflow_rows.shape[0]), batch_size):
            end = min(start + batch_size, int(overflow_rows.shape[0]))
            batch_rows = overflow_rows[start:end]
            suffix_input = _suffix_residual(batch_rows, fixed_prefix_levels, updated_codes)
            suffix_codes, _ = _beam_candidate_rqkmeans_codes(
                suffix_input,
                suffix_codebooks,
                beam_width=int(beam_width),
                batch_size=int(batch_size),
                device=torch_device,
                logger=logger,
                log_progress=False,
            )
            candidate_codes = np.repeat(updated_codes[batch_rows, None, :], int(suffix_codes.shape[1]), axis=1)
            candidate_codes[:, :, fixed_prefix_levels:] = suffix_codes
            candidate_codes_tensor = torch.from_numpy(candidate_codes).to(device=torch_device, dtype=torch.long)
            candidate_keys_tensor = _encode_candidate_keys_torch(candidate_codes_tensor)
            used_positions = torch.searchsorted(used_keys_tensor, candidate_keys_tensor.reshape(-1)).reshape_as(candidate_keys_tensor)
            in_range = used_positions < int(used_keys_tensor.numel())
            matched = torch.zeros_like(in_range, dtype=torch.bool)
            if bool(in_range.any().item()):
                matched[in_range] = used_keys_tensor[used_positions[in_range]] == candidate_keys_tensor[in_range]
            available = (~matched).detach().cpu().numpy()
            candidate_keys = candidate_keys_tensor.detach().cpu().numpy().astype(np.int64, copy=False)

            chosen_codes = updated_codes[batch_rows].copy()
            assigned_mask = np.zeros(int(batch_rows.shape[0]), dtype=np.bool_)
            batch_chosen_keys: set[int] = set()
            for row_pos in range(int(batch_rows.shape[0])):
                for beam_pos in np.flatnonzero(available[row_pos]).tolist():
                    candidate_key = int(candidate_keys[row_pos, beam_pos])
                    if candidate_key in batch_chosen_keys or candidate_key in used_keys:
                        continue
                    chosen_codes[row_pos] = candidate_codes[row_pos, beam_pos]
                    assigned_mask[row_pos] = True
                    batch_chosen_keys.add(candidate_key)
                    break

            updated_codes[batch_rows] = chosen_codes
            assigned_count = int(assigned_mask.sum())
            if assigned_count > 0:
                assigned_keys = np.asarray(_encode_code_keys(chosen_codes[assigned_mask], codebook_size), dtype=np.int64)
                used_keys.update(int(key) for key in assigned_keys.tolist())
                used_keys_tensor = torch.from_numpy(np.asarray(sorted(used_keys), dtype=np.int64)).to(device=torch_device, dtype=torch.long)
                reassigned_item_count += assigned_count
                assigned_to_unused_sid_count += assigned_count
            unresolved_item_count += int(batch_rows.shape[0]) - assigned_count
            processed_count += int(batch_rows.shape[0])
            if processed_count == int(batch_rows.shape[0]) or processed_count % 50000 == 0 or processed_count == int(overflow_rows.shape[0]):
                logger.info(
                    (
                        "RQ-KMeans suffix reassignment progress: pass=%s fixed_prefix_levels=%d "
                        "overflow_items=%d/%d assigned_to_unused_sid=%d unresolved_items=%d"
                    ),
                    pass_name,
                    int(fixed_prefix_levels),
                    int(processed_count),
                    int(overflow_rows.shape[0]),
                    int(assigned_to_unused_sid_count),
                    int(unresolved_item_count),
                )

        after_stats = _summarize_code_collisions(updated_codes)
        return updated_codes, {
            "pass": pass_name,
            "fixed_prefix_levels": int(fixed_prefix_levels),
            "large_bucket_count": int(large_bucket_count),
            "overflow_item_count": int(overflow_item_count),
            "reassigned_item_count": int(reassigned_item_count),
            "unresolved_item_count": int(unresolved_item_count),
            "assigned_to_unused_sid_count": int(assigned_to_unused_sid_count),
            "before_collision_ratio": float(before_stats["collision_ratio"]),
            "after_collision_ratio": float(after_stats["collision_ratio"]),
            "before_bucket_max": int(before_stats["bucket_max"]),
            "after_bucket_max": int(after_stats["bucket_max"]),
            "elapsed_sec": float(time.perf_counter() - pass_started_at),
        }

    primary_fixed_prefix_levels = max(level_count - 1, 0)
    pass_stats: list[dict[str, object]] = []
    output_codes, primary_stats = _run_suffix_pass(output_codes, fixed_prefix_levels=primary_fixed_prefix_levels, pass_name="primary")
    pass_stats.append(primary_stats)
    fallback_fixed_prefix_levels = max(level_count - 2, 0)
    fallback_threshold = float(fallback_collision_ratio)
    if (
        fallback_fixed_prefix_levels < primary_fixed_prefix_levels
        and fallback_threshold >= 0.0
        and float(primary_stats["after_collision_ratio"]) > fallback_threshold
    ):
        output_codes, fallback_stats = _run_suffix_pass(output_codes, fixed_prefix_levels=fallback_fixed_prefix_levels, pass_name="fallback")
        pass_stats.append(fallback_stats)

    final_stats = _summarize_code_collisions(output_codes)
    final_keys = _encode_code_keys(output_codes, codebook_size)
    _, final_starts, final_ends = _collect_bucket_ranges(final_keys)
    final_lengths = (final_ends - final_starts).astype(np.int64, copy=False)
    final_large_bucket_count = int(np.sum(final_lengths > max_bucket_size))
    total_overflow = int(sum(int(stats["overflow_item_count"]) for stats in pass_stats))
    total_reassigned = int(sum(int(stats["reassigned_item_count"]) for stats in pass_stats))
    total_unresolved = int(sum(int(stats["unresolved_item_count"]) for stats in pass_stats))
    total_assigned_unused = int(sum(int(stats["assigned_to_unused_sid_count"]) for stats in pass_stats))
    logger.info(
        (
            "RQ-KMeans suffix reassignment done: threshold=%d passes=%d overflow_items=%d "
            "reassigned=%d unresolved=%d collision_ratio=%.4f->%.4f bucket_max=%d->%d elapsed=%.2fs"
        ),
        int(max_bucket_size),
        int(len(pass_stats)),
        int(total_overflow),
        int(total_reassigned),
        int(total_unresolved),
        float(initial_stats["collision_ratio"]),
        float(final_stats["collision_ratio"]),
        int(initial_stats["bucket_max"]),
        int(final_stats["bucket_max"]),
        time.perf_counter() - started_at,
    )
    return LargeBucketReassignResult(
        codes=output_codes,
        stats={
            "enabled": True,
            "reassign_strategy": "suffix_only",
            "max_bucket_size": int(max_bucket_size),
            "candidate_beam_width": int(beam_width),
            "candidate_batch_size": int(batch_size),
            "fallback_collision_ratio": float(fallback_collision_ratio),
            "fixed_prefix_levels_primary": int(primary_fixed_prefix_levels),
            "fixed_prefix_levels_fallback": int(fallback_fixed_prefix_levels),
            "pass_stats": pass_stats,
            "initial_bucket_max": int(initial_stats["bucket_max"]),
            "initial_bucket_p95": float(initial_stats["bucket_p95"]),
            "large_bucket_count": int(pass_stats[0]["large_bucket_count"]),
            "overflow_item_count": int(total_overflow),
            "reassigned_item_count": int(total_reassigned),
            "unresolved_item_count": int(total_unresolved),
            "assigned_to_unused_sid_count": int(total_assigned_unused),
            "resolved_large_bucket_count": int(int(pass_stats[0]["large_bucket_count"]) - final_large_bucket_count),
            "unresolved_large_bucket_count": int(final_large_bucket_count),
            "initial_collision_ratio": float(initial_stats["collision_ratio"]),
            "final_collision_ratio": float(final_stats["collision_ratio"]),
            "final_bucket_max": int(final_stats["bucket_max"]),
            "final_bucket_p95": float(final_stats["bucket_p95"]),
            "elapsed_sec": float(time.perf_counter() - started_at),
        },
    )



def _sample_rows(
    data: np.ndarray,
    *,
    sample_size: int,
    random_state: int,
) -> np.ndarray:
    if sample_size <= 0 or sample_size >= int(data.shape[0]):
        return data
    rng = np.random.RandomState(int(random_state))
    indices = rng.choice(int(data.shape[0]), size=int(sample_size), replace=False)
    return data[np.asarray(indices, dtype=np.int64)]


def _kmeans_plus_plus_init(
    data: np.ndarray,
    *,
    cluster_count: int,
    random_state: int,
    device: torch.device,
) -> np.ndarray:
    if int(cluster_count) > int(data.shape[0]):
        raise ValueError(
            f"kmeans++ init requires cluster_count <= sample_count, got k={cluster_count} sample_count={data.shape[0]}"
        )
    rng = np.random.RandomState(int(random_state))
    sample_tensor = torch.from_numpy(data).to(device=device, dtype=torch.float32)
    centers = torch.empty((int(cluster_count), int(data.shape[1])), device=device, dtype=torch.float32)
    first_idx = int(rng.randint(0, int(data.shape[0])))
    centers[0] = sample_tensor[first_idx]

    closest_dist_sq = torch.sum((sample_tensor - centers[0].unsqueeze(0)) ** 2, dim=1)
    for center_idx in range(1, int(cluster_count)):
        total_distance = float(closest_dist_sq.sum().item())
        if total_distance <= 0.0:
            random_indices = rng.choice(int(data.shape[0]), size=int(cluster_count - center_idx), replace=False)
            centers[center_idx:] = sample_tensor[torch.from_numpy(random_indices).to(device=device, dtype=torch.long)]
            break
        threshold = float(rng.random_sample()) * total_distance
        cumulative = torch.cumsum(closest_dist_sq, dim=0)
        next_idx = int(torch.searchsorted(cumulative, torch.tensor(threshold, device=device, dtype=torch.float32), right=False).item())
        centers[center_idx] = sample_tensor[next_idx]
        candidate_dist_sq = torch.sum((sample_tensor - centers[center_idx].unsqueeze(0)) ** 2, dim=1)
        closest_dist_sq = torch.minimum(closest_dist_sq, candidate_dist_sq)
    return centers.detach().cpu().numpy().astype(np.float32, copy=False)


def _compute_balanced_capacities(
    *,
    item_count: int,
    cluster_count: int,
    random_state: int,
) -> np.ndarray:
    base = int(item_count // cluster_count)
    remainder = int(item_count % cluster_count)
    capacities = np.full(cluster_count, base, dtype=np.int32)
    if remainder > 0:
        rng = np.random.RandomState(int(random_state))
        capacities[rng.permutation(cluster_count)[:remainder]] += 1
    return capacities


def _assign_balanced(
    data: np.ndarray,
    centers: np.ndarray,
    *,
    batch_size: int,
    top_candidates: int,
    random_state: int,
    device: torch.device,
) -> np.ndarray:
    item_count = int(data.shape[0])
    cluster_count = int(centers.shape[0])
    capacities = _compute_balanced_capacities(
        item_count=item_count,
        cluster_count=cluster_count,
        random_state=int(random_state),
    )
    topk = max(2, min(int(top_candidates), cluster_count))
    priority, candidate_indices = _topk_priority_and_indices(
        data=data,
        centers=centers,
        topk=topk,
        batch_size=int(batch_size),
        device=device,
    )
    order = np.argsort(priority, kind="mergesort")[::-1]
    labels = np.full(item_count, -1, dtype=np.int32)
    remaining = capacities.copy()

    def _capacity_take_mask(candidate_clusters: np.ndarray) -> np.ndarray:
        if candidate_clusters.size == 0:
            return np.zeros(0, dtype=np.bool_)
        sort_idx = np.argsort(candidate_clusters, kind="mergesort")
        sorted_clusters = candidate_clusters[sort_idx]
        group_start = np.empty(sorted_clusters.shape[0], dtype=np.bool_)
        group_start[0] = True
        group_start[1:] = sorted_clusters[1:] != sorted_clusters[:-1]
        group_starts = np.maximum.accumulate(
            np.where(group_start, np.arange(sorted_clusters.shape[0], dtype=np.int32), 0)
        )
        within_group = np.arange(sorted_clusters.shape[0], dtype=np.int32) - group_starts
        sorted_take_mask = within_group < remaining[sorted_clusters]
        take_mask = np.zeros_like(sorted_take_mask, dtype=np.bool_)
        take_mask[sort_idx] = sorted_take_mask
        if bool(take_mask.any()):
            used = np.bincount(candidate_clusters[take_mask], minlength=cluster_count).astype(np.int32, copy=False)
            remaining[: used.shape[0]] -= used
        return take_mask

    pending_rows = order.astype(np.int64, copy=False)
    pending_candidates = candidate_indices[order]
    for rank in range(pending_candidates.shape[1]):
        if pending_rows.size == 0:
            break
        candidate_clusters = pending_candidates[:, rank].astype(np.int32, copy=False)
        take_mask = _capacity_take_mask(candidate_clusters)
        if bool(take_mask.any()):
            labels[pending_rows[take_mask]] = candidate_clusters[take_mask]
            pending_rows = pending_rows[~take_mask]
            pending_candidates = pending_candidates[~take_mask]

    while pending_rows.size > 0:
        available_clusters = np.nonzero(remaining > 0)[0]
        if available_clusters.size == 0:
            raise ValueError("Balanced assignment failed: no remaining cluster capacity.")
        fallback_topk = min(max(2, int(top_candidates)), int(available_clusters.size))
        fallback_indices_local = _topk_indices(
            data=data[pending_rows],
            centers=centers[available_clusters],
            topk=fallback_topk,
            batch_size=int(batch_size),
            device=device,
        )
        fallback_candidates = available_clusters[fallback_indices_local]
        progress = False
        for rank in range(fallback_candidates.shape[1]):
            if pending_rows.size == 0:
                break
            candidate_clusters = fallback_candidates[:, rank].astype(np.int32, copy=False)
            take_mask = _capacity_take_mask(candidate_clusters)
            if bool(take_mask.any()):
                progress = True
                labels[pending_rows[take_mask]] = candidate_clusters[take_mask]
                pending_rows = pending_rows[~take_mask]
                fallback_candidates = fallback_candidates[~take_mask]
        if not progress:
            raise ValueError("Balanced assignment failed during fallback refinement: no progress made.")
    return labels


def _recompute_centers(
    data: np.ndarray,
    labels: np.ndarray,
    *,
    cluster_count: int,
    fallback_centers: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    embedding_dim = int(data.shape[1])
    sums = torch.zeros((int(cluster_count), embedding_dim), device=device, dtype=torch.float32)
    counts = torch.zeros(int(cluster_count), device=device, dtype=torch.float32)
    label_array = labels.astype(np.int64, copy=False)
    for start in range(0, int(data.shape[0]), int(batch_size)):
        end = min(start + int(batch_size), int(data.shape[0]))
        batch_tensor = torch.from_numpy(data[start:end]).to(device=device, dtype=torch.float32)
        batch_labels = torch.from_numpy(label_array[start:end]).to(device=device, dtype=torch.long)
        ones = torch.ones(batch_labels.shape[0], device=device, dtype=torch.float32)
        counts.index_add_(0, batch_labels, ones)
        sums.index_add_(0, batch_labels, batch_tensor)
    output = torch.from_numpy(np.asarray(fallback_centers, dtype=np.float32)).to(device=device, dtype=torch.float32)
    valid = counts > 0
    if bool(valid.any()):
        output[valid] = sums[valid] / counts[valid].unsqueeze(-1)
    return output.detach().cpu().numpy().astype(np.float32, copy=False)


def _fit_level_kmeans(
    data: np.ndarray,
    *,
    cluster_count: int,
    config: RqKmeansConfig,
    level_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    seed = int(config.random_state + level_idx)
    started_at = time.perf_counter()
    device = _resolve_torch_device(config.device)
    init_sample = _sample_rows(
        data,
        sample_size=int(config.init_sample_size),
        random_state=seed,
    )
    centers = _kmeans_plus_plus_init(
        init_sample,
        cluster_count=int(cluster_count),
        random_state=seed,
        device=device,
    )
    labels = np.zeros(int(data.shape[0]), dtype=np.int32)
    for iter_idx in range(int(config.max_iter)):
        labels = _assign_nearest(
            data=data,
            centers=centers,
            batch_size=int(config.assignment_batch_size),
            device=device,
        )
        new_centers = _recompute_centers(
            data=data,
            labels=labels,
            cluster_count=int(cluster_count),
            fallback_centers=centers,
            batch_size=int(config.batch_size),
            device=device,
        )
        center_shift = float(np.mean((new_centers.astype(np.float64) - centers.astype(np.float64)) ** 2))
        centers = new_centers
        LOGGER.info(
            "RQ-KMeans refine: level=%d/%d iter=%d/%d center_shift=%.8f",
            int(level_idx + 1),
            int(config.num_codebooks),
            int(iter_idx + 1),
            int(config.max_iter),
            center_shift,
        )
        if center_shift <= float(config.tol):
            break
    LOGGER.info(
        "RQ-KMeans level %d/%d fitted with custom KMeans: k=%d elapsed=%.2fs",
        int(level_idx + 1),
        int(config.num_codebooks),
        int(cluster_count),
        time.perf_counter() - started_at,
    )
    return centers, labels


def _fit_level_balanced_kmeans(
    data: np.ndarray,
    *,
    cluster_count: int,
    config: RqKmeansConfig,
    level_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    device = _resolve_torch_device(config.device)
    centers, labels = _fit_level_kmeans(
        data=data,
        cluster_count=int(cluster_count),
        config=config,
        level_idx=int(level_idx),
    )
    for refine_idx in range(int(config.balance_refine_iters)):
        refine_started_at = time.perf_counter()
        labels = _assign_balanced(
            data=data,
            centers=centers,
            batch_size=int(config.assignment_batch_size),
            top_candidates=int(config.top_candidates),
            random_state=int(config.random_state + level_idx * 100 + refine_idx),
            device=device,
        )
        centers = _recompute_centers(
            data=data,
            labels=labels,
            cluster_count=int(cluster_count),
            fallback_centers=centers,
            batch_size=int(config.batch_size),
            device=device,
        )
        LOGGER.info(
            (
                "RQ-KMeans balanced refine: level=%d/%d pass=%d/%d "
                "elapsed=%.2fs"
            ),
            int(level_idx + 1),
            int(config.num_codebooks),
            int(refine_idx + 1),
            int(config.balance_refine_iters),
            time.perf_counter() - refine_started_at,
        )
    return centers, labels


def fit_rqkmeans(
    embeddings: torch.Tensor | np.ndarray,
    config: RqKmeansConfig,
) -> RqKmeansFitResult:
    data = _as_numpy_float32(embeddings)
    if int(config.input_dim) != int(data.shape[1]):
        raise ValueError(
            f"RQ-KMeans input_dim mismatch: config={config.input_dim} actual={data.shape[1]}"
        )
    if str(config.cluster_method) not in {"kmeans", "balanced_kmeans"}:
        raise ValueError(
            f"Unsupported cluster_method={config.cluster_method!r}. Expected 'kmeans' or 'balanced_kmeans'."
        )

    preprocessing_metadata: dict[str, float | int | str | bool] = {"method": "none"}
    transform_arrays: dict[str, np.ndarray] = {}
    residual = data.copy()
    all_codes: list[np.ndarray] = []
    codebooks: list[np.ndarray] = []
    level_usage: list[dict[str, float | int]] = []
    for level_idx, cluster_count in enumerate(config.codebook_size):
        level_started_at = time.perf_counter()
        if int(cluster_count) <= 0:
            raise ValueError(f"Invalid codebook size at level {level_idx + 1}: {cluster_count}")
        if int(cluster_count) > int(data.shape[0]):
            raise ValueError(
                f"Codebook size at level {level_idx + 1} exceeds item count: k={cluster_count} items={data.shape[0]}"
            )
        level_input = residual
        if str(config.cluster_method) == "kmeans":
            centers, labels = _fit_level_kmeans(
                data=level_input,
                cluster_count=int(cluster_count),
                config=config,
                level_idx=int(level_idx),
            )
        else:
            centers, labels = _fit_level_balanced_kmeans(
                data=level_input,
                cluster_count=int(cluster_count),
                config=config,
                level_idx=int(level_idx),
            )
        residual = level_input - centers[labels]
        codebooks.append(centers.astype(np.float32, copy=False))
        all_codes.append(labels.astype(np.int32, copy=False))
        prefix_codes = np.stack(all_codes, axis=1).astype(np.int32, copy=False)
        collision_stats = _summarize_code_collisions(prefix_codes)
        used_codes = int(np.unique(labels).shape[0])
        usage_entry: dict[str, float | int] = {
            "level": int(level_idx + 1),
            "used_codes": used_codes,
            "total_codes": int(cluster_count),
            "usage_ratio": float(used_codes / int(cluster_count)),
            "elapsed_sec": float(time.perf_counter() - level_started_at),
        }
        level_usage.append(usage_entry)
        LOGGER.info(
            (
                "RQ-KMeans level done: level=%d/%d k=%d used=%d usage_ratio=%.4f "
                "residual_mse=%.6f elapsed=%.2fs"
            ),
            int(level_idx + 1),
            int(config.num_codebooks),
            int(cluster_count),
            int(used_codes),
            float(used_codes / int(cluster_count)),
            float(np.mean(residual.astype(np.float64) ** 2)),
            time.perf_counter() - level_started_at,
        )
        LOGGER.info(
            (
                "RQ-KMeans collision stats: levels=1..%d unique=%d collision_ratio=%.4f "
                "bucket_mean=%.2f bucket_p95=%.2f bucket_max=%d"
            ),
            int(level_idx + 1),
            int(collision_stats["unique_sid_count"]),
            float(collision_stats["collision_ratio"]),
            float(collision_stats["bucket_mean"]),
            float(collision_stats["bucket_p95"]),
            int(collision_stats["bucket_max"]),
        )

    reconstruction = data - residual
    reconstruction_mse = float(np.mean((data.astype(np.float64) - reconstruction.astype(np.float64)) ** 2))
    codes = np.stack(all_codes, axis=1).astype(np.int32, copy=False)
    return RqKmeansFitResult(
        codebooks=codebooks,
        codes=codes,
        reconstruction_mse=reconstruction_mse,
        level_usage=level_usage,
        cluster_method=str(config.cluster_method),
        preprocessing_metadata=preprocessing_metadata,
        transform_arrays=transform_arrays,
    )
