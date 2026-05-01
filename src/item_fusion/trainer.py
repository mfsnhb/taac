from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Mapping

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.item_fusion.model import ItemFusionEncoder


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class ItemFusionConfig:
    primary_mm_dim: int
    aux_mm_dim: int
    feature_ids: tuple[str, ...]
    feature_vocab_sizes: tuple[int, ...]
    field_dim: int = 16
    hidden_dim: int = 512
    fusion_dim: int = 0
    device: str = "cuda"
    batch_size: int = 4096
    epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-6
    p_primary_drop: float = 0.3
    p_aux_drop: float = 0.1
    p_feat_drop: float = 0.1
    fusion_recon_cosine_weight: float = 1.0
    mm_recon_cosine_weight: float = 0.1
    aux_fusion_recon_cosine_weight: float = 0.1
    feat_distill_cosine_weight: float = 0.5
    feat_distill_mse_weight: float = 0.1
    log_every_batches: int = 0


@dataclass(slots=True)
class ItemFusionFitResult:
    model: torch.nn.Module
    best_state_dict: dict[str, torch.Tensor] | None
    best_loss: float
    best_epoch: int


def item_fusion_config_from_dict(
    config_dict: Mapping[str, object],
    *,
    primary_mm_dim: int,
    aux_mm_dim: int,
    feature_ids: tuple[str, ...],
    feature_vocab_sizes: tuple[int, ...],
) -> ItemFusionConfig:
    fusion_dim = int(config_dict.get("fusion_dim", 0))
    if fusion_dim <= 0:
        fusion_dim = int(primary_mm_dim)
    return ItemFusionConfig(
        primary_mm_dim=int(primary_mm_dim),
        aux_mm_dim=int(aux_mm_dim),
        feature_ids=tuple(str(feature_id) for feature_id in feature_ids),
        feature_vocab_sizes=tuple(int(size) for size in feature_vocab_sizes),
        field_dim=int(config_dict.get("field_dim", 16)),
        hidden_dim=int(config_dict.get("hidden_dim", 512)),
        fusion_dim=int(fusion_dim),
        device=str(config_dict.get("device", "cuda")),
        batch_size=int(config_dict.get("batch_size", 4096)),
        epochs=int(config_dict.get("epochs", 5)),
        lr=float(config_dict.get("lr", 1e-3)),
        weight_decay=float(config_dict.get("weight_decay", 1e-6)),
        p_primary_drop=float(config_dict.get("p_primary_drop", config_dict.get("p_mm_drop", 0.3))),
        p_aux_drop=float(config_dict.get("p_aux_drop", 0.1)),
        p_feat_drop=float(config_dict.get("p_feat_drop", 0.1)),
        fusion_recon_cosine_weight=float(config_dict.get("fusion_recon_cosine_weight", 1.0)),
        mm_recon_cosine_weight=float(config_dict.get("mm_recon_cosine_weight", 0.1)),
        aux_fusion_recon_cosine_weight=float(config_dict.get("aux_fusion_recon_cosine_weight", 0.1)),
        feat_distill_cosine_weight=float(config_dict.get("feat_distill_cosine_weight", 0.5)),
        feat_distill_mse_weight=float(config_dict.get("feat_distill_mse_weight", 0.1)),
        log_every_batches=int(config_dict.get("log_every_batches", 0)),
    )


def build_item_fusion_model(config: ItemFusionConfig) -> ItemFusionEncoder:
    return ItemFusionEncoder(
        primary_mm_dim=int(config.primary_mm_dim),
        aux_mm_dim=int(config.aux_mm_dim),
        feature_vocab_sizes=tuple(config.feature_vocab_sizes),
        field_dim=int(config.field_dim),
        hidden_dim=int(config.hidden_dim),
        fusion_dim=int(config.fusion_dim),
        p_primary_drop=float(config.p_primary_drop),
        p_aux_drop=float(config.p_aux_drop),
        p_feat_drop=float(config.p_feat_drop),
    )


def _cosine_reconstruction_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - torch.nn.functional.cosine_similarity(prediction, target, dim=-1, eps=1e-12).mean()


def fit_item_fusion(
    model: torch.nn.Module,
    *,
    primary_mm_embeddings: torch.Tensor,
    aux_mm_embeddings: torch.Tensor,
    feature_ids: torch.Tensor,
    has_aux_mm: torch.Tensor,
    has_item_feat: torch.Tensor,
    config: ItemFusionConfig,
) -> ItemFusionFitResult:
    row_count = int(primary_mm_embeddings.shape[0])
    if (
        row_count != feature_ids.shape[0]
        or row_count != has_aux_mm.shape[0]
        or row_count != has_item_feat.shape[0]
    ):
        raise ValueError(
            "primary_mm_embeddings, aux_mm_embeddings, feature_ids, has_aux_mm, and has_item_feat "
            "must have the same first dimension."
        )
    if aux_mm_embeddings.shape[0] != row_count:
        raise ValueError("aux_mm_embeddings must have the same first dimension as primary_mm_embeddings.")

    dataset = TensorDataset(
        primary_mm_embeddings.to(dtype=torch.float32),
        aux_mm_embeddings.to(dtype=torch.float32),
        feature_ids.to(dtype=torch.long),
        has_aux_mm.to(dtype=torch.bool),
        has_item_feat.to(dtype=torch.bool),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=int(config.batch_size),
        shuffle=True,
        drop_last=False,
    )

    device = torch.device(config.device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.lr),
        weight_decay=float(config.weight_decay),
    )

    best_state_dict: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    best_epoch = -1

    for epoch in range(int(config.epochs)):
        model.train()
        epoch_loss = 0.0
        epoch_fusion_cos = 0.0
        epoch_feat_cos = 0.0
        epoch_feat_mse = 0.0
        epoch_primary_cos = 0.0
        epoch_aux_cos = 0.0
        batch_count = 0

        for batch_index, (batch_primary, batch_aux, batch_feat, batch_has_aux, batch_has_feat) in enumerate(dataloader, start=1):
            batch_primary = batch_primary.to(device, dtype=torch.float32)
            batch_aux = batch_aux.to(device, dtype=torch.float32)
            batch_feat = batch_feat.to(device, dtype=torch.long)
            batch_has_aux = batch_has_aux.to(device, dtype=torch.bool)
            batch_has_feat = batch_has_feat.to(device, dtype=torch.bool)
            batch_has_primary = torch.ones(batch_primary.shape[0], device=device, dtype=torch.bool)

            output = model(
                primary_mm_embeddings=batch_primary,
                aux_mm_embeddings=batch_aux,
                feature_ids=batch_feat,
                has_primary_mm=batch_has_primary,
                has_aux_mm=batch_has_aux,
                has_item_feat=batch_has_feat,
            )
            fusion_cos = _cosine_reconstruction_loss(output.fused_primary_reconstruction, batch_primary)
            primary_cos = _cosine_reconstruction_loss(output.primary_reconstruction, batch_primary)
            if bool(batch_has_feat.any()):
                feat_cos = _cosine_reconstruction_loss(output.feat_reconstruction[batch_has_feat], batch_primary[batch_has_feat])
                feat_mse = torch.nn.functional.mse_loss(
                    output.feat_reconstruction[batch_has_feat],
                    batch_primary[batch_has_feat],
                )
            else:
                feat_cos = batch_primary.new_zeros(())
                feat_mse = batch_primary.new_zeros(())
            if output.fused_aux_reconstruction is not None and bool(batch_has_aux.any()):
                aux_cos = _cosine_reconstruction_loss(
                    output.fused_aux_reconstruction[batch_has_aux],
                    batch_aux[batch_has_aux],
                )
            else:
                aux_cos = batch_primary.new_zeros(())

            total_loss = (
                float(config.fusion_recon_cosine_weight) * fusion_cos
                + float(config.mm_recon_cosine_weight) * primary_cos
                + float(config.aux_fusion_recon_cosine_weight) * aux_cos
                + float(config.feat_distill_cosine_weight) * feat_cos
                + float(config.feat_distill_mse_weight) * feat_mse
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            batch_count += 1
            epoch_loss += float(total_loss.item())
            epoch_fusion_cos += float(fusion_cos.item())
            epoch_feat_cos += float(feat_cos.item())
            epoch_feat_mse += float(feat_mse.item())
            epoch_primary_cos += float(primary_cos.item())
            epoch_aux_cos += float(aux_cos.item())

            if int(config.log_every_batches) > 0 and (
                batch_index == 1 or batch_index % int(config.log_every_batches) == 0
            ):
                LOGGER.info(
                    (
                        "item_fusion train progress: epoch=%d/%d batch=%d loss=%.6f "
                        "fusion_cos=%.6f feat_cos=%.6f feat_mse=%.6f primary_cos=%.6f aux_cos=%.6f"
                    ),
                    epoch + 1,
                    int(config.epochs),
                    batch_index,
                    float(total_loss.item()),
                    float(fusion_cos.item()),
                    float(feat_cos.item()),
                    float(feat_mse.item()),
                    float(primary_cos.item()),
                    float(aux_cos.item()),
                )

        if batch_count == 0:
            raise ValueError("No item fusion batches were produced during training.")

        avg_loss = epoch_loss / batch_count
        avg_fusion_cos = epoch_fusion_cos / batch_count
        avg_feat_cos = epoch_feat_cos / batch_count
        avg_feat_mse = epoch_feat_mse / batch_count
        avg_primary_cos = epoch_primary_cos / batch_count
        avg_aux_cos = epoch_aux_cos / batch_count
        LOGGER.info(
            (
                "item_fusion epoch=%d/%d avg_total_loss=%.6f avg_fusion_cos=%.6f "
                "avg_feat_cos=%.6f avg_feat_mse=%.6f avg_primary_cos=%.6f avg_aux_cos=%.6f"
            ),
            epoch + 1,
            int(config.epochs),
            avg_loss,
            avg_fusion_cos,
            avg_feat_cos,
            avg_feat_mse,
            avg_primary_cos,
            avg_aux_cos,
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_epoch = epoch + 1
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    return ItemFusionFitResult(
        model=model,
        best_state_dict=best_state_dict,
        best_loss=float(best_loss),
        best_epoch=int(best_epoch),
    )
