from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(slots=True)
class ItemFusionForwardOutput:
    fused_embeddings: torch.Tensor
    feat_only_embeddings: torch.Tensor
    fused_primary_reconstruction: torch.Tensor
    fused_aux_reconstruction: torch.Tensor | None
    feat_reconstruction: torch.Tensor
    primary_reconstruction: torch.Tensor


class ItemFeatureEncoder(nn.Module):
    def __init__(
        self,
        feature_vocab_sizes: tuple[int, ...],
        *,
        field_dim: int,
        hidden_dim: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.feature_vocab_sizes = tuple(int(size) for size in feature_vocab_sizes)
        self.field_dim = int(field_dim)
        self.output_dim = int(output_dim)
        self.embeddings = nn.ModuleList(
            nn.Embedding(int(vocab_size) + 1, self.field_dim, padding_idx=0)
            for vocab_size in self.feature_vocab_sizes
        )
        self.projection = nn.Sequential(
            nn.LayerNorm(len(self.feature_vocab_sizes) * self.field_dim),
            nn.Linear(len(self.feature_vocab_sizes) * self.field_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.output_dim),
        )

    def forward(self, feature_ids: torch.Tensor) -> torch.Tensor:
        if feature_ids.ndim != 2 or feature_ids.shape[1] != len(self.embeddings):
            raise ValueError(
                f"Expected feature_ids shape [B, {len(self.embeddings)}], got {tuple(feature_ids.shape)}"
            )
        encoded_fields = [
            embedding(feature_ids[:, feature_idx])
            for feature_idx, embedding in enumerate(self.embeddings)
        ]
        merged = torch.cat(encoded_fields, dim=-1)
        return self.projection(merged)


class ItemFusionEncoder(nn.Module):
    def __init__(
        self,
        *,
        primary_mm_dim: int,
        aux_mm_dim: int,
        feature_vocab_sizes: tuple[int, ...],
        field_dim: int,
        hidden_dim: int,
        fusion_dim: int,
        p_primary_drop: float = 0.0,
        p_aux_drop: float = 0.0,
        p_feat_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.primary_mm_dim = int(primary_mm_dim)
        self.aux_mm_dim = int(aux_mm_dim)
        self.fusion_dim = int(fusion_dim)
        self.feature_vocab_sizes = tuple(int(size) for size in feature_vocab_sizes)
        self.p_primary_drop = float(p_primary_drop)
        self.p_aux_drop = float(p_aux_drop)
        self.p_feat_drop = float(p_feat_drop)

        self.primary_mm_encoder = nn.Sequential(
            nn.LayerNorm(self.primary_mm_dim),
            nn.Linear(self.primary_mm_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.fusion_dim),
        )
        self.aux_mm_encoder = (
            nn.Sequential(
                nn.LayerNorm(self.aux_mm_dim),
                nn.Linear(self.aux_mm_dim, int(hidden_dim)),
                nn.GELU(),
                nn.Linear(int(hidden_dim), self.fusion_dim),
            )
            if self.aux_mm_dim > 0
            else None
        )
        self.feature_encoder = ItemFeatureEncoder(
            feature_vocab_sizes=self.feature_vocab_sizes,
            field_dim=int(field_dim),
            hidden_dim=int(hidden_dim),
            output_dim=self.fusion_dim,
        )
        self.gate = nn.Sequential(
            nn.Linear(self.fusion_dim * 3 + 3, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.fusion_dim * 2),
            nn.Sigmoid(),
        )
        self.output_norm = nn.LayerNorm(self.fusion_dim)
        self.primary_reconstruction_head = nn.Sequential(
            nn.Linear(self.fusion_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.primary_mm_dim),
        )
        self.aux_reconstruction_head = (
            nn.Sequential(
                nn.Linear(self.fusion_dim, int(hidden_dim)),
                nn.GELU(),
                nn.Linear(int(hidden_dim), self.aux_mm_dim),
            )
            if self.aux_mm_dim > 0
            else None
        )

    def _apply_modality_dropout(
        self,
        *,
        has_primary_mm: torch.Tensor,
        has_aux_mm: torch.Tensor,
        has_item_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        keep_primary = has_primary_mm.to(dtype=torch.bool)
        keep_aux = has_aux_mm.to(dtype=torch.bool)
        keep_feat = has_item_feat.to(dtype=torch.bool)
        if not self.training:
            return keep_primary, keep_aux, keep_feat

        overlap_primary = keep_primary & (keep_aux | keep_feat)
        if bool(overlap_primary.any()) and self.p_primary_drop > 0.0:
            overlap_rows = torch.nonzero(overlap_primary, as_tuple=False).squeeze(-1)
            primary_drop_mask = torch.rand(len(overlap_rows), device=keep_primary.device) < float(self.p_primary_drop)
            keep_primary[overlap_rows[primary_drop_mask]] = False

        overlap_aux = keep_aux & (keep_primary | keep_feat)
        if bool(overlap_aux.any()) and self.p_aux_drop > 0.0:
            overlap_rows = torch.nonzero(overlap_aux, as_tuple=False).squeeze(-1)
            aux_drop_mask = torch.rand(len(overlap_rows), device=keep_aux.device) < float(self.p_aux_drop)
            keep_aux[overlap_rows[aux_drop_mask]] = False

        overlap_feat = keep_feat & (keep_primary | keep_aux)
        if bool(overlap_feat.any()) and self.p_feat_drop > 0.0:
            overlap_rows = torch.nonzero(overlap_feat, as_tuple=False).squeeze(-1)
            feat_drop_mask = torch.rand(len(overlap_rows), device=keep_feat.device) < float(self.p_feat_drop)
            keep_feat[overlap_rows[feat_drop_mask]] = False

        both_dropped = ~(keep_primary | keep_aux | keep_feat)
        if bool(both_dropped.any()):
            fallback_rows = torch.nonzero(both_dropped, as_tuple=False).squeeze(-1)
            keep_primary[fallback_rows] = has_primary_mm[fallback_rows]
            unresolved = fallback_rows[~keep_primary[fallback_rows]]
            if unresolved.numel() > 0:
                keep_aux[unresolved] = has_aux_mm[unresolved]
            unresolved = fallback_rows[~(keep_primary[fallback_rows] | keep_aux[fallback_rows])]
            if unresolved.numel() > 0:
                keep_feat[unresolved] = has_item_feat[unresolved]
        return keep_primary, keep_aux, keep_feat

    def forward(
        self,
        *,
        primary_mm_embeddings: torch.Tensor,
        aux_mm_embeddings: torch.Tensor | None,
        feature_ids: torch.Tensor,
        has_primary_mm: torch.Tensor,
        has_aux_mm: torch.Tensor,
        has_item_feat: torch.Tensor,
    ) -> ItemFusionForwardOutput:
        primary_proj = self.primary_mm_encoder(primary_mm_embeddings)
        if self.aux_mm_encoder is not None and aux_mm_embeddings is not None:
            aux_proj = self.aux_mm_encoder(aux_mm_embeddings)
        else:
            aux_proj = torch.zeros_like(primary_proj)
        feat_proj = self.feature_encoder(feature_ids)

        keep_primary, keep_aux, keep_feat = self._apply_modality_dropout(
            has_primary_mm=has_primary_mm,
            has_aux_mm=has_aux_mm,
            has_item_feat=has_item_feat,
        )
        primary_mask = keep_primary.to(dtype=primary_proj.dtype).unsqueeze(-1)
        aux_mask = keep_aux.to(dtype=primary_proj.dtype).unsqueeze(-1)
        feat_mask = keep_feat.to(dtype=feat_proj.dtype).unsqueeze(-1)
        gated_input = torch.cat(
            [
                primary_proj * primary_mask,
                aux_proj * aux_mask,
                feat_proj * feat_mask,
                has_primary_mm.to(dtype=primary_proj.dtype).unsqueeze(-1),
                has_aux_mm.to(dtype=primary_proj.dtype).unsqueeze(-1),
                has_item_feat.to(dtype=primary_proj.dtype).unsqueeze(-1),
            ],
            dim=-1,
        )
        gate_values = self.gate(gated_input).view(-1, 2, self.fusion_dim)
        aux_alpha = gate_values[:, 0]
        feat_alpha = gate_values[:, 1]
        fused = (
            primary_proj * primary_mask
            + aux_alpha * aux_proj * aux_mask
            + feat_alpha * feat_proj * feat_mask
        )
        fused = self.output_norm(fused)
        fused = F.normalize(fused, p=2.0, dim=-1, eps=1e-12)

        feat_only = self.output_norm(feat_proj)
        feat_only = F.normalize(feat_only, p=2.0, dim=-1, eps=1e-12)

        fused_aux_reconstruction = (
            self.aux_reconstruction_head(fused)
            if self.aux_reconstruction_head is not None
            else None
        )

        return ItemFusionForwardOutput(
            fused_embeddings=fused,
            feat_only_embeddings=feat_only,
            fused_primary_reconstruction=self.primary_reconstruction_head(fused),
            fused_aux_reconstruction=fused_aux_reconstruction,
            feat_reconstruction=self.primary_reconstruction_head(feat_only),
            primary_reconstruction=self.primary_reconstruction_head(self.output_norm(primary_proj)),
        )
