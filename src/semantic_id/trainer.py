from __future__ import annotations

from collections import Counter
import logging
import math
from dataclasses import dataclass
from typing import Mapping

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.semantic_id.rqvae import RQVAE


@dataclass(slots=True)
class RqvaeConfig:
    input_dim: int
    model_type: str = "mlp"
    hidden_channels: tuple[int, ...] = (64, 64)
    decoder_hidden_channels: tuple[int, ...] | None = None
    latent_dim: int = 32
    num_codebooks: int = 2
    codebook_size: tuple[int, ...] = (256, 256)
    shared_codebook: bool = False
    kmeans_method: str = "kmeans"
    kmeans_iters: int = 25
    distances_method: str = "l2"
    loss_beta: float = 0.25
    device: str = "cuda"
    batch_size: int = 4096
    epochs: int = 20
    lr: float = 1e-3
    kmeans_init_samples: int = 50000
    encode_batch_size: int = 16384
    log_every_batches: int = 0
    codebook_usage_sample_size: int = 0
    codebook_usage_eval_batch_size: int = 16384
    early_stopping: bool = False
    early_stopping_patience: int = 0
    early_stopping_monitor: str = "sid_quality"
    early_stopping_sid_min_delta: float = 0.0
    early_stopping_loss_min_delta: float = 0.0
    early_stopping_warmup_epochs: int = 0
    latent_l2_normalize: bool = False


@dataclass(slots=True)
class RqvaeFitResult:
    model: torch.nn.Module
    best_loss_state_dict: dict[str, torch.Tensor] | None
    best_loss: float
    best_loss_epoch: int
    best_collision_state_dict: dict[str, torch.Tensor] | None
    best_collision: float | None
    best_collision_epoch: int


def rqvae_config_from_dict(
    config_dict: Mapping[str, object],
    *,
    input_dim: int,
) -> RqvaeConfig:
    model_type = str(config_dict.get("model_type", "mlp")).strip().lower()
    if model_type not in {"mlp", "identity"}:
        raise ValueError(f"Unsupported model_type={model_type!r}. Expected one of ['mlp', 'identity'].")

    if model_type == "identity":
        hidden_channels: tuple[int, ...] = ()
        decoder_hidden_channels: tuple[int, ...] | None = None
        latent_dim = int(input_dim)
    else:
        hidden_values = config_dict.get("hidden_channels")
        if hidden_values is None:
            raise ValueError("model_type=mlp requires hidden_channels in the RQ-VAE config.")
        hidden_channels = tuple(int(value) for value in hidden_values)  # type: ignore[arg-type]
        if not hidden_channels:
            raise ValueError("model_type=mlp requires at least one hidden_channels entry.")
        decoder_values = config_dict.get("decoder_hidden_channels")
        decoder_hidden_channels = (
            tuple(int(value) for value in decoder_values)  # type: ignore[arg-type]
            if decoder_values is not None
            else None
        )
        latent_value = config_dict.get("latent_dim")
        if latent_value is None:
            raise ValueError("model_type=mlp requires latent_dim in the RQ-VAE config.")
        latent_dim = int(latent_value)

    early_stopping_loss_min_delta = float(
        config_dict.get(
            "early_stopping_loss_min_delta",
            config_dict.get("early_stopping_min_delta", 0.0),
        )
    )
    early_stopping_sid_min_delta = float(
        config_dict.get(
            "early_stopping_sid_min_delta",
            config_dict.get("early_stopping_min_delta", 0.0),
        )
    )

    return RqvaeConfig(
        input_dim=int(input_dim),
        model_type=model_type,
        hidden_channels=hidden_channels,
        decoder_hidden_channels=decoder_hidden_channels,
        latent_dim=int(latent_dim),
        num_codebooks=int(config_dict["num_codebooks"]),
        codebook_size=tuple(int(value) for value in config_dict["codebook_size"]),  # type: ignore[arg-type]
        shared_codebook=bool(config_dict["shared_codebook"]),
        kmeans_method=str(config_dict["kmeans_method"]),
        kmeans_iters=int(config_dict["kmeans_iters"]),
        distances_method=str(config_dict["distances_method"]),
        loss_beta=float(config_dict["loss_beta"]),
        device=str(config_dict["device"]),
        batch_size=int(config_dict["batch_size"]),
        epochs=int(config_dict["epochs"]),
        lr=float(config_dict["lr"]),
        kmeans_init_samples=int(config_dict.get("kmeans_init_samples", 50000)),
        encode_batch_size=int(config_dict.get("encode_batch_size", 16384)),
        log_every_batches=int(config_dict.get("log_every_batches", 0)),
        codebook_usage_sample_size=int(config_dict.get("codebook_usage_sample_size", 0)),
        codebook_usage_eval_batch_size=int(config_dict.get("codebook_usage_eval_batch_size", 16384)),
        early_stopping=bool(config_dict.get("early_stopping", False)),
        early_stopping_patience=int(config_dict.get("early_stopping_patience", 0)),
        early_stopping_monitor=str(config_dict.get("early_stopping_monitor", "sid_quality")).strip().lower(),
        early_stopping_sid_min_delta=early_stopping_sid_min_delta,
        early_stopping_loss_min_delta=early_stopping_loss_min_delta,
        early_stopping_warmup_epochs=int(config_dict.get("early_stopping_warmup_epochs", 0)),
        latent_l2_normalize=bool(config_dict.get("latent_l2_normalize", False)),
    )


def build_rqvae(config: RqvaeConfig) -> torch.nn.Module:
    return RQVAE(
        input_dim=config.input_dim,
        model_type=config.model_type,
        hidden_channels=list(config.hidden_channels),
        decoder_hidden_channels=(
            list(config.decoder_hidden_channels) if config.decoder_hidden_channels is not None else None
        ),
        latent_dim=config.latent_dim,
        num_codebooks=config.num_codebooks,
        codebook_size=list(config.codebook_size),
        shared_codebook=config.shared_codebook,
        kmeans_method=config.kmeans_method,
        kmeans_iters=config.kmeans_iters,
        distances_method=config.distances_method,
        loss_beta=config.loss_beta,
        device=config.device,
        latent_l2_normalize=config.latent_l2_normalize,
    )


def _sample_embeddings(
    embeddings: torch.Tensor,
    sample_size: int,
) -> torch.Tensor:
    if sample_size <= 0 or embeddings.shape[0] <= sample_size:
        return embeddings
    indices = torch.randperm(embeddings.shape[0])[:sample_size]
    return embeddings.index_select(0, indices)


@torch.no_grad()
def _collect_sid_metrics(
    model: torch.nn.Module,
    embeddings: torch.Tensor,
    config: RqvaeConfig,
) -> dict[str, object] | None:
    sample_size = int(config.codebook_usage_sample_size)
    if sample_size <= 0 or embeddings.shape[0] <= sample_size:
        sampled = embeddings
        scope = "full"
    else:
        sampled = _sample_embeddings(embeddings, sample_size)
        scope = "sample"
    if sampled.numel() == 0:
        return None

    was_training = model.training
    model.eval()

    sid_chunks: list[torch.Tensor] = []
    eval_batch_size = max(1, int(config.codebook_usage_eval_batch_size))
    for start in range(0, sampled.shape[0], eval_batch_size):
        end = min(start + eval_batch_size, sampled.shape[0])
        batch = sampled[start:end].to(config.device, dtype=torch.float32)
        sid_chunks.append(model._get_codebook(batch).detach().cpu())  # type: ignore[attr-defined]

    if was_training:
        model.train()

    sid_matrix = torch.cat(sid_chunks, dim=0)
    if sid_matrix.ndim != 2 or sid_matrix.shape[0] == 0:
        return None

    codebook_usage: list[dict[str, float | int]] = []
    for level_idx in range(sid_matrix.shape[1]):
        used_codes = int(torch.unique(sid_matrix[:, level_idx]).numel())
        total_codes = int(
            config.codebook_size[level_idx]
            if level_idx < len(config.codebook_size)
            else config.codebook_size[-1]
        )
        usage_ratio = float(used_codes / total_codes) if total_codes > 0 else 0.0
        codebook_usage.append(
            {
                "level": level_idx + 1,
                "used": used_codes,
                "total": total_codes,
                "ratio": usage_ratio,
            }
        )

    sid_tuples = [tuple(int(v) for v in row) for row in sid_matrix.tolist()]
    bucket_counter = Counter(sid_tuples)
    bucket_sizes = torch.tensor(list(bucket_counter.values()), dtype=torch.float32)

    unique_sid = int(len(bucket_counter))
    total_items = int(sid_matrix.shape[0])
    distinct_ratio = float(unique_sid / total_items)
    collision_ratio = 1.0 - distinct_ratio
    bucket_mean = float(bucket_sizes.mean().item())
    bucket_p95 = float(torch.quantile(bucket_sizes, 0.95).item())
    bucket_max = int(bucket_sizes.max().item())
    joint_probs = bucket_sizes / float(total_items)
    joint_entropy = float((-(joint_probs * torch.log(joint_probs.clamp(min=1e-8))).sum()).item())
    max_joint_states = max(1, min(total_items, math.prod(config.codebook_size)))
    joint_entropy_ratio = float(joint_entropy / max(math.log(float(max_joint_states)), 1e-8))
    marginal_entropy_sum = 0.0
    for level_idx in range(sid_matrix.shape[1]):
        level_counts = torch.bincount(
            sid_matrix[:, level_idx],
            minlength=int(config.codebook_size[level_idx] if level_idx < len(config.codebook_size) else config.codebook_size[-1]),
        ).to(dtype=torch.float32)
        level_probs = level_counts[level_counts > 0] / float(total_items)
        marginal_entropy_sum += float((-(level_probs * torch.log(level_probs.clamp(min=1e-8))).sum()).item())
    total_correlation = max(0.0, marginal_entropy_sum - joint_entropy)
    max_total_correlation = max(sum(math.log(float(size)) for size in config.codebook_size), 1e-8)
    total_correlation_ratio = float(total_correlation / max_total_correlation)
    sid_quality_score = float(distinct_ratio + joint_entropy_ratio - total_correlation_ratio)

    return {
        "scope": scope,
        "sample_size": total_items,
        "unique_sid": unique_sid,
        "distinct_ratio": distinct_ratio,
        "collision_ratio": collision_ratio,
        "bucket_mean": bucket_mean,
        "bucket_p95": bucket_p95,
        "bucket_max": bucket_max,
        "joint_entropy": joint_entropy,
        "joint_entropy_ratio": joint_entropy_ratio,
        "total_correlation": total_correlation,
        "total_correlation_ratio": total_correlation_ratio,
        "sid_quality_score": sid_quality_score,
        "codebook_usage": codebook_usage,
    }


def _is_better_early_stop_candidate(
    *,
    monitor: str,
    best_epoch: int,
    sid_quality_score: float | None,
    best_sid_quality_score: float | None,
    avg_total_loss: float,
    best_avg_total_loss: float,
    sid_min_delta: float,
    loss_min_delta: float,
) -> tuple[bool, str]:
    if best_epoch == 0:
        return True, "initial"

    if monitor == "avg_total_loss":
        if (best_avg_total_loss - avg_total_loss) > loss_min_delta:
            return True, "avg_total_loss"
        return False, "stale"

    if sid_quality_score is None or best_sid_quality_score is None:
        if (best_avg_total_loss - avg_total_loss) > loss_min_delta:
            return True, "avg_total_loss_fallback"
        return False, "stale"

    sid_gap = sid_quality_score - best_sid_quality_score
    if sid_gap > sid_min_delta:
        return True, "sid_quality"
    if abs(sid_gap) <= sid_min_delta and (best_avg_total_loss - avg_total_loss) > loss_min_delta:
        return True, "avg_total_loss_tiebreak"
    return False, "stale"


def fit_rqvae(
    model: torch.nn.Module,
    embeddings: torch.Tensor,
    config: RqvaeConfig,
) -> RqvaeFitResult:
    logger = logging.getLogger(__name__)
    dataset = TensorDataset(embeddings)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    model.initialize_codebooks(
        embeddings,
        sample_size=config.kmeans_init_samples,
        encode_batch_size=config.encode_batch_size,
    )
    model.train()
    total_batches = len(loader)
    log_every = int(config.log_every_batches) if config.log_every_batches > 0 else max(1, total_batches // 10)
    logger.info(
        "Starting RQ-VAE training: items=%d, batch_size=%d, batches_per_epoch=%d, epochs=%d",
        len(dataset),
        config.batch_size,
        total_batches,
        config.epochs,
    )
    early_stopping_enabled = bool(config.early_stopping and int(config.early_stopping_patience) > 0)
    early_stop_monitor = str(config.early_stopping_monitor).strip().lower()
    if early_stopping_enabled and early_stop_monitor not in {"sid_quality", "avg_total_loss"}:
        raise ValueError(
            f"Unsupported early_stopping_monitor={config.early_stopping_monitor!r}. "
            "Expected one of ['sid_quality', 'avg_total_loss']."
        )
    if early_stopping_enabled:
        logger.info(
            (
                "Early stopping enabled: patience=%d sid_min_delta=%.6f loss_min_delta=%.6f "
                "warmup_epochs=%d monitor=%s"
            ),
            int(config.early_stopping_patience),
            float(config.early_stopping_sid_min_delta),
            float(config.early_stopping_loss_min_delta),
            int(config.early_stopping_warmup_epochs),
            early_stop_monitor,
        )

    best_epoch = 0
    best_sid_quality_score: float | None = None
    best_early_stop_avg_total_loss = float("inf")
    lowest_avg_total_loss = float("inf")
    stale_epochs = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_state_loaded = False
    completed_epochs = 0
    best_loss_epoch = 0
    best_loss_state_dict: dict[str, torch.Tensor] | None = None
    best_collision: float | None = None
    best_collision_epoch = 0
    best_collision_state_dict: dict[str, torch.Tensor] | None = None

    for epoch_idx in range(config.epochs):
        epoch_total_loss_sum = 0.0
        epoch_recon_loss_sum = 0.0
        epoch_rq_loss_sum = 0.0
        epoch_usage_entropy_sum = 0.0
        logger.info("Epoch %d/%d started", epoch_idx + 1, config.epochs)
        for batch_idx, (batch_embeddings,) in enumerate(loader, start=1):
            batch_embeddings = batch_embeddings.to(config.device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch_embeddings)
            output.total_loss.backward()
            optimizer.step()
            total_loss_value = float(output.total_loss.detach().item())
            recon_loss_value = float(output.recon_loss.detach().item())
            rq_loss_value = float(output.rq_loss.detach().item())
            usage_entropy_value = float(output.usage_entropy.detach().item())
            epoch_total_loss_sum += total_loss_value
            epoch_recon_loss_sum += recon_loss_value
            epoch_rq_loss_sum += rq_loss_value
            epoch_usage_entropy_sum += usage_entropy_value
            if batch_idx == 1 or batch_idx % log_every == 0 or batch_idx == total_batches:
                logger.info(
                    "Epoch %d/%d batch %d/%d total_loss=%.6f recon_loss=%.6f rq_loss=%.6f joint_entropy=%.6f",
                    epoch_idx + 1,
                    config.epochs,
                    batch_idx,
                    total_batches,
                    total_loss_value,
                    recon_loss_value,
                    rq_loss_value,
                    usage_entropy_value,
                )

        logger.info(
            "Epoch %d/%d finished avg_total_loss=%.6f avg_recon_loss=%.6f avg_rq_loss=%.6f avg_joint_entropy=%.6f",
            epoch_idx + 1,
            config.epochs,
            epoch_total_loss_sum / total_batches,
            epoch_recon_loss_sum / total_batches,
            epoch_rq_loss_sum / total_batches,
            epoch_usage_entropy_sum / total_batches,
        )
        avg_total_loss = float(epoch_total_loss_sum / total_batches)
        completed_epochs = epoch_idx + 1
        if avg_total_loss < lowest_avg_total_loss:
            lowest_avg_total_loss = avg_total_loss
            best_loss_epoch = completed_epochs
            best_loss_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        sid_metrics = _collect_sid_metrics(model=model, embeddings=embeddings, config=config)
        if sid_metrics is not None:
            usage_items = sid_metrics["codebook_usage"]
            usage_summary = ", ".join(
                [
                    f"L{int(item['level'])}:{int(item['used'])}/{int(item['total'])} ({float(item['ratio']):.2%})"
                    for item in usage_items
                ]
            )
            logger.info(
                (
                    "Epoch %d/%d SID metrics [scope=%s items=%d] usage=[%s] "
                    "unique=%d collision_ratio=%.4f bucket_mean=%.2f bucket_p95=%.2f bucket_max=%d "
                    "joint_entropy=%.4f joint_entropy_ratio=%.4f total_correlation=%.4f "
                    "total_correlation_ratio=%.4f sid_quality_score=%.4f"
                ),
                epoch_idx + 1,
                config.epochs,
                str(sid_metrics["scope"]),
                int(sid_metrics["sample_size"]),
                usage_summary,
                int(sid_metrics["unique_sid"]),
                float(sid_metrics["collision_ratio"]),
                float(sid_metrics["bucket_mean"]),
                float(sid_metrics["bucket_p95"]),
                int(sid_metrics["bucket_max"]),
                float(sid_metrics["joint_entropy"]),
                float(sid_metrics["joint_entropy_ratio"]),
                float(sid_metrics["total_correlation"]),
                float(sid_metrics["total_correlation_ratio"]),
                float(sid_metrics["sid_quality_score"]),
            )
            collision_ratio = float(sid_metrics["collision_ratio"])
            if best_collision is None or collision_ratio < best_collision:
                best_collision = collision_ratio
                best_collision_epoch = completed_epochs
                best_collision_state_dict = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                logger.info(
                    "Best collision checkpoint updated: epoch=%d collision_ratio=%.6f",
                    best_collision_epoch,
                    best_collision,
                )
        if avg_total_loss <= lowest_avg_total_loss:
            logger.info(
                "Best loss checkpoint updated: epoch=%d avg_total_loss=%.6f",
                best_loss_epoch,
                avg_total_loss,
            )

        if early_stopping_enabled and completed_epochs > int(config.early_stopping_warmup_epochs):
            sid_quality_score = (
                float(sid_metrics["sid_quality_score"])
                if sid_metrics is not None and "sid_quality_score" in sid_metrics
                else None
            )
            improved, update_reason = _is_better_early_stop_candidate(
                monitor=early_stop_monitor,
                best_epoch=best_epoch,
                sid_quality_score=sid_quality_score,
                best_sid_quality_score=best_sid_quality_score,
                avg_total_loss=avg_total_loss,
                best_avg_total_loss=best_early_stop_avg_total_loss,
                sid_min_delta=float(config.early_stopping_sid_min_delta),
                loss_min_delta=float(config.early_stopping_loss_min_delta),
            )
            if improved:
                best_epoch = completed_epochs
                best_sid_quality_score = sid_quality_score
                best_early_stop_avg_total_loss = avg_total_loss
                stale_epochs = 0
                best_state_dict = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                logger.info(
                    (
                        "Early stopping update: best_epoch=%d best_sid_quality=%s "
                        "best_avg_total_loss=%.6f reason=%s"
                    ),
                    best_epoch,
                    "None" if best_sid_quality_score is None else f"{best_sid_quality_score:.6f}",
                    best_early_stop_avg_total_loss,
                    update_reason,
                )
            else:
                stale_epochs += 1
                logger.info(
                    "Early stopping patience: stale_epochs=%d/%d",
                    stale_epochs,
                    int(config.early_stopping_patience),
                )
                if stale_epochs >= int(config.early_stopping_patience):
                    logger.info(
                        (
                            "Early stopping triggered at epoch %d/%d; "
                            "best_epoch=%d best_sid_quality=%s best_avg_total_loss=%.6f"
                        ),
                        completed_epochs,
                        config.epochs,
                        best_epoch,
                        "None" if best_sid_quality_score is None else f"{best_sid_quality_score:.6f}",
                        best_early_stop_avg_total_loss,
                    )
                    if best_state_dict is not None:
                        model.load_state_dict(best_state_dict)
                        best_state_loaded = True
                    break

    if early_stopping_enabled and best_state_dict is not None and not best_state_loaded:
        if best_epoch != completed_epochs:
            model.load_state_dict(best_state_dict)
            logger.info(
                "Loaded best checkpoint after training: best_epoch=%d best_sid_quality=%s best_avg_total_loss=%.6f",
                best_epoch,
                "None" if best_sid_quality_score is None else f"{best_sid_quality_score:.6f}",
                best_early_stop_avg_total_loss,
            )
    return RqvaeFitResult(
        model=model,
        best_loss_state_dict=best_loss_state_dict,
        best_loss=float(lowest_avg_total_loss),
        best_loss_epoch=int(best_loss_epoch),
        best_collision_state_dict=best_collision_state_dict,
        best_collision=None if best_collision is None else float(best_collision),
        best_collision_epoch=int(best_collision_epoch),
    )
