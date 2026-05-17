from __future__ import annotations

import torch

from src.generative.item_tower import TrainableItemTower


class ItemTowerPretrainModel(torch.nn.Module):
    def __init__(
        self,
        *,
        item_tower: TrainableItemTower,
    ) -> None:
        super().__init__()
        self.item_tower = item_tower

    def embed_item_ids(
        self,
        item_ids: torch.Tensor,
        item_feature_ids: torch.Tensor | None = None,
        item_hotness_ids: torch.Tensor | None = None,
        item_mm81_embeddings: torch.Tensor | None = None,
        item_mm82_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if item_feature_ids is None:
            raise ValueError("item_feature_ids must be provided.")
        return self.item_tower(
            item_ids=item_ids,
            item_feature_ids=item_feature_ids,
            item_hotness_ids=item_hotness_ids,
            item_mm81_embeddings=item_mm81_embeddings,
            item_mm82_embeddings=item_mm82_embeddings,
        )
