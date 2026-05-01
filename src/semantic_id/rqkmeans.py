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
    rotation_method: str = "none"
    rotation_sample_size: int = 200000
    rotation_whiten: bool = False
    rotation_eps: float = 1e-6
    residual_l2_normalize: bool = False
    residual_l2_eps: float = 1e-12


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
class CollisionReassignResult:
    codes: np.ndarray
    stats: dict[str, float | int | bool]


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
        rotation_method=str(config_dict.get("rotation_method", "none")).strip().lower(),
        rotation_sample_size=int(config_dict.get("rotation_sample_size", 200000)),
        rotation_whiten=bool(config_dict.get("rotation_whiten", False)),
        rotation_eps=float(config_dict.get("rotation_eps", 1e-6)),
        residual_l2_normalize=bool(config_dict.get("residual_l2_normalize", False)),
        residual_l2_eps=float(config_dict.get("residual_l2_eps", 1e-12)),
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


def _l2_normalize_rows_inplace(data: np.ndarray, *, eps: float) -> dict[str, float]:
    norms = np.sqrt(np.einsum("ij,ij->i", data, data, dtype=np.float32)).astype(np.float32, copy=False)
    safe_norms = np.maximum(norms, float(eps)).astype(np.float32, copy=False)
    data /= safe_norms[:, None]
    return {
        "norm_mean": float(np.mean(norms.astype(np.float64))),
        "norm_p05": float(np.quantile(norms.astype(np.float64), 0.05)),
        "norm_p50": float(np.quantile(norms.astype(np.float64), 0.50)),
        "norm_p95": float(np.quantile(norms.astype(np.float64), 0.95)),
    }


def _fit_pca_rotation(
    data: np.ndarray,
    *,
    sample_size: int,
    random_state: int,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float | int | str]]:
    sample = _sample_rows(
        data,
        sample_size=int(sample_size),
        random_state=int(random_state),
    ).astype(np.float64, copy=True)
    mean = np.mean(sample, axis=0, dtype=np.float64)
    sample -= mean
    cov = np.matmul(sample.T, sample) / max(1, int(sample.shape[0]) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = np.maximum(eigenvalues[order], float(eps))
    rotation = eigenvectors[:, order]
    whitening_scale = 1.0 / np.sqrt(sorted_eigenvalues)
    explained = sorted_eigenvalues / max(float(np.sum(sorted_eigenvalues)), float(eps))
    metadata: dict[str, float | int | str] = {
        "method": "pca_rotation",
        "sample_size": int(sample.shape[0]),
        "explained_variance_top1": float(explained[0]),
        "explained_variance_top8": float(np.sum(explained[: min(8, explained.shape[0])])),
        "explained_variance_top32": float(np.sum(explained[: min(32, explained.shape[0])])),
        "eigenvalue_min": float(sorted_eigenvalues[-1]),
        "eigenvalue_max": float(sorted_eigenvalues[0]),
    }
    return (
        mean.astype(np.float32, copy=False),
        rotation.astype(np.float32, copy=False),
        whitening_scale.astype(np.float32, copy=False),
        metadata,
    )


def _apply_rotation_transform(
    data: np.ndarray,
    *,
    mean: np.ndarray,
    rotation: np.ndarray,
    whitening_scale: np.ndarray | None,
    batch_size: int,
) -> np.ndarray:
    output = np.empty_like(data, dtype=np.float32)
    batch_size = max(1, int(batch_size))
    rotation_matrix = np.asarray(rotation, dtype=np.float32)
    mean_vector = np.asarray(mean, dtype=np.float32)
    scale_vector = None if whitening_scale is None else np.asarray(whitening_scale, dtype=np.float32)
    for start in range(0, int(data.shape[0]), batch_size):
        end = min(start + batch_size, int(data.shape[0]))
        transformed = np.matmul(data[start:end] - mean_vector, rotation_matrix)
        if scale_vector is not None:
            transformed = transformed * scale_vector
        output[start:end] = transformed.astype(np.float32, copy=False)
    return output


def _preprocess_rqkmeans_data(
    data: np.ndarray,
    config: RqKmeansConfig,
) -> tuple[np.ndarray, dict[str, float | int | str | bool], dict[str, np.ndarray]]:
    method = str(config.rotation_method).strip().lower()
    metadata: dict[str, float | int | str | bool] = {
        "rotation_method": method,
        "rotation_whiten": bool(config.rotation_whiten),
        "residual_l2_normalize": bool(config.residual_l2_normalize),
    }
    transform_arrays: dict[str, np.ndarray] = {}
    if method in {"", "none", "identity"}:
        return data, metadata, transform_arrays
    if method not in {"pca", "pca_rotation", "opq", "opq_pca"}:
        raise ValueError(
            f"Unsupported rotation_method={config.rotation_method!r}. "
            "Expected one of: none, pca, pca_rotation, opq, opq_pca."
        )

    started_at = time.perf_counter()
    mean, rotation, whitening_scale, rotation_metadata = _fit_pca_rotation(
        data,
        sample_size=int(config.rotation_sample_size),
        random_state=int(config.random_state),
        eps=float(config.rotation_eps),
    )
    transformed = _apply_rotation_transform(
        data,
        mean=mean,
        rotation=rotation,
        whitening_scale=whitening_scale if bool(config.rotation_whiten) else None,
        batch_size=int(config.batch_size),
    )
    metadata.update(rotation_metadata)
    metadata.update(
        {
            "rotation_method": "opq_pca",
            "rotation_elapsed_sec": float(time.perf_counter() - started_at),
        }
    )
    transform_arrays["rotation_mean"] = mean
    transform_arrays["rotation_matrix"] = rotation
    if bool(config.rotation_whiten):
        transform_arrays["rotation_whitening_scale"] = whitening_scale
    LOGGER.info(
        (
            "RQ-KMeans rotation preprocessing: method=%s whiten=%s sample=%d "
            "top1_var=%.4f top32_var=%.4f elapsed=%.2fs"
        ),
        str(metadata["rotation_method"]),
        bool(config.rotation_whiten),
        int(rotation_metadata["sample_size"]),
        float(rotation_metadata["explained_variance_top1"]),
        float(rotation_metadata["explained_variance_top32"]),
        float(metadata["rotation_elapsed_sec"]),
    )
    return transformed, metadata, transform_arrays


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


def _collect_collision_ranges(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if keys.ndim != 1:
        raise ValueError(f"Expected 1D key array, got shape={keys.shape}")
    if int(keys.shape[0]) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    order = np.argsort(keys, kind="mergesort").astype(np.int64, copy=False)
    sorted_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1].astype(np.int64, copy=False)
    ends = np.r_[starts[1:], int(keys.shape[0])].astype(np.int64, copy=False)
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
        if start == 0 or end == item_count or end % max(batch_size * 20, batch_size) == 0:
            logger.info(
                "RQ-KMeans collision candidate search: processed=%d/%d beam_width=%d elapsed=%.2fs",
                int(end),
                int(item_count),
                int(beam_width),
                time.perf_counter() - started_at,
            )
    return output_codes, output_costs


def reassign_colliding_rqkmeans_codes(
    embeddings: torch.Tensor | np.ndarray,
    *,
    item_ids: Sequence[int],
    codebooks: Sequence[np.ndarray],
    codes: np.ndarray,
    codebook_size: Sequence[int],
    beam_width: int = 8,
    batch_size: int = 1024,
    device: str = "cuda",
    logger: logging.Logger | None = None,
) -> CollisionReassignResult:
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

    started_at = time.perf_counter()
    initial_keys = _encode_code_keys(codes_array, codebook_size)
    order, collision_starts, collision_ends = _collect_collision_ranges(initial_keys)
    collision_group_count = int(collision_starts.shape[0])
    colliding_item_count = int(np.sum(collision_ends - collision_starts))
    if collision_group_count == 0 or int(beam_width) <= 1:
        return CollisionReassignResult(
            codes=codes_array.copy(),
            stats={
                "enabled": True,
                "collision_group_count": collision_group_count,
                "colliding_item_count": colliding_item_count,
                "candidate_beam_width": int(max(1, beam_width)),
                "candidate_batch_size": int(max(1, batch_size)),
                "reassigned_item_count": 0,
                "resolved_group_count": 0,
                "unresolved_group_count": collision_group_count,
                "elapsed_sec": float(time.perf_counter() - started_at),
            },
        )

    group_lengths = (collision_ends - collision_starts).astype(np.int64, copy=False)
    group_offsets = np.r_[0, np.cumsum(group_lengths)].astype(np.int64, copy=False)
    colliding_rows = np.empty(int(group_offsets[-1]), dtype=np.int64)
    for group_idx, (start, end) in enumerate(zip(collision_starts, collision_ends)):
        colliding_rows[int(group_offsets[group_idx]) : int(group_offsets[group_idx + 1])] = order[
            int(start) : int(end)
        ]
    is_colliding = np.zeros(int(codes_array.shape[0]), dtype=np.bool_)
    is_colliding[colliding_rows] = True
    taken_keys = set(int(value) for value in initial_keys[~is_colliding].tolist())
    reserved_collision_keys = set(int(initial_keys[int(order[int(start)])]) for start in collision_starts.tolist())

    candidate_codes, candidate_costs = _beam_candidate_rqkmeans_codes(
        data[colliding_rows],
        codebooks,
        beam_width=int(beam_width),
        batch_size=int(batch_size),
        device=_resolve_torch_device(device),
        logger=logger,
    )
    flat_candidate_codes = candidate_codes.reshape(-1, int(codes_array.shape[1]))
    candidate_keys = _encode_code_keys(flat_candidate_codes, codebook_size).reshape(
        candidate_codes.shape[0],
        candidate_codes.shape[1],
    )

    output_codes = codes_array.copy()
    reassigned_item_count = 0
    resolved_group_count = 0
    unresolved_group_count = 0
    cursor = 0
    item_id_array = np.asarray([int(item_id) for item_id in item_ids], dtype=np.int64)
    sorted_group_indices = np.argsort(-group_lengths, kind="mergesort")

    for progress_idx, group_idx_raw in enumerate(sorted_group_indices, start=1):
        group_idx = int(group_idx_raw)
        group_start = int(group_offsets[group_idx])
        group_end = int(group_offsets[group_idx + 1])
        group_rows = colliding_rows[group_start:group_end]
        group_original_key = int(initial_keys[int(group_rows[0])])
        group_candidate_keys = candidate_keys[group_start:group_end]
        group_candidate_codes = candidate_codes[group_start:group_end]
        group_costs = candidate_costs[group_start:group_end]
        if group_costs.shape[1] >= 2:
            cost_gap = group_costs[:, 1] - group_costs[:, 0]
        else:
            cost_gap = np.full(group_costs.shape[0], np.inf, dtype=np.float32)
        local_order = np.lexsort((item_id_array[group_rows], -cost_gap))
        group_chosen_keys: list[int] = []

        for local_pos in local_order.tolist():
            chosen_key: int | None = None
            chosen_code: np.ndarray | None = None
            seen_row_keys: set[int] = set()
            for beam_pos in range(int(group_candidate_keys.shape[1])):
                candidate_key = int(group_candidate_keys[local_pos, beam_pos])
                if candidate_key in seen_row_keys:
                    continue
                seen_row_keys.add(candidate_key)
                if candidate_key in taken_keys:
                    continue
                if candidate_key != group_original_key and candidate_key in reserved_collision_keys:
                    continue
                chosen_key = candidate_key
                chosen_code = group_candidate_codes[local_pos, beam_pos]
                break
            if chosen_key is None or chosen_code is None:
                row_idx = int(group_rows[local_pos])
                chosen_key = int(initial_keys[row_idx])
                chosen_code = codes_array[row_idx]
            row_idx = int(group_rows[local_pos])
            if not np.array_equal(chosen_code, codes_array[row_idx]):
                reassigned_item_count += 1
            output_codes[row_idx] = chosen_code
            taken_keys.add(int(chosen_key))
            group_chosen_keys.append(int(chosen_key))

        if len(set(group_chosen_keys)) == int(group_rows.shape[0]):
            resolved_group_count += 1
        else:
            unresolved_group_count += 1
        cursor += int(group_rows.shape[0])
        if progress_idx == 1 or progress_idx % 5000 == 0 or progress_idx == collision_group_count:
            logger.info(
                (
                    "RQ-KMeans collision reassignment progress: groups=%d/%d "
                    "colliding_items=%d reassigned_items=%d resolved_groups=%d unresolved_groups=%d"
                ),
                int(progress_idx),
                int(collision_group_count),
                int(cursor),
                int(reassigned_item_count),
                int(resolved_group_count),
                int(unresolved_group_count),
            )

    final_keys = _encode_code_keys(output_codes, codebook_size)
    final_order, final_collision_starts, final_collision_ends = _collect_collision_ranges(final_keys)
    del final_order
    final_collision_group_count = int(final_collision_starts.shape[0])
    final_colliding_item_count = int(np.sum(final_collision_ends - final_collision_starts))
    return CollisionReassignResult(
        codes=output_codes,
        stats={
            "enabled": True,
            "collision_group_count": collision_group_count,
            "colliding_item_count": colliding_item_count,
            "candidate_beam_width": int(beam_width),
            "candidate_batch_size": int(batch_size),
            "reassigned_item_count": int(reassigned_item_count),
            "resolved_group_count": int(resolved_group_count),
            "unresolved_group_count": int(unresolved_group_count),
            "final_collision_group_count": int(final_collision_group_count),
            "final_colliding_item_count": int(final_colliding_item_count),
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

    data, preprocessing_metadata, transform_arrays = _preprocess_rqkmeans_data(data, config)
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
        if bool(config.residual_l2_normalize):
            residual_norm_stats = _l2_normalize_rows_inplace(
                residual,
                eps=float(config.residual_l2_eps),
            )
            level_input = residual
            LOGGER.info(
                (
                    "RQ-KMeans residual normalized: level=%d/%d norm_mean=%.6f "
                    "norm_p50=%.6f norm_p95=%.6f"
                ),
                int(level_idx + 1),
                int(config.num_codebooks),
                float(residual_norm_stats["norm_mean"]),
                float(residual_norm_stats["norm_p50"]),
                float(residual_norm_stats["norm_p95"]),
            )
        else:
            level_input = residual
            residual_norm_stats = {}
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
        for key, value in residual_norm_stats.items():
            usage_entry[f"input_{key}"] = float(value)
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
