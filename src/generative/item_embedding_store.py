from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from src.item_fusion.io import load_precomputed_embedding_parquet


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class ItemEmbeddingStore:
    embeddings: torch.Tensor
    index_by_item_id: torch.Tensor
    item_id_by_index: torch.Tensor
    embedding_dim: int
    item_count: int
    max_item_id: int
    metadata: dict[str, float | int | str | bool]
    neighbor_item_ids: torch.Tensor | None = None

    @classmethod
    def from_parquet(
        cls,
        embedding_path: str,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> ItemEmbeddingStore:
        item_ids, embeddings, metadata = load_precomputed_embedding_parquet(embedding_path)
        if not item_ids:
            raise ValueError(f"No item embeddings found in {embedding_path}")
        embeddings = embeddings.to(dtype=dtype).contiguous()
        item_id_tensor = torch.tensor(item_ids, dtype=torch.long)
        max_item_id = int(item_id_tensor.max().item())
        index_by_item_id = torch.full((max_item_id + 1,), -1, dtype=torch.long)
        index_by_item_id[item_id_tensor] = torch.arange(item_id_tensor.shape[0], dtype=torch.long)
        return cls(
            embeddings=embeddings,
            index_by_item_id=index_by_item_id,
            item_id_by_index=item_id_tensor.contiguous(),
            embedding_dim=int(embeddings.shape[1]),
            item_count=int(embeddings.shape[0]),
            max_item_id=max_item_id,
            metadata=dict(metadata),
        )

    def lookup(self, item_ids: torch.Tensor) -> torch.Tensor:
        item_ids_cpu = item_ids.detach().to(dtype=torch.long, device="cpu")
        flat_item_ids = item_ids_cpu.reshape(-1)
        output = torch.zeros(
            (flat_item_ids.shape[0], int(self.embedding_dim)),
            dtype=self.embeddings.dtype,
        )
        valid_mask = (flat_item_ids >= 0) & (flat_item_ids <= int(self.max_item_id))
        if bool(valid_mask.any()):
            row_indices = self.index_by_item_id[flat_item_ids[valid_mask]]
            found_mask = row_indices >= 0
            if bool(found_mask.any()):
                output_rows = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)[found_mask]
                output[output_rows] = self.embeddings.index_select(0, row_indices[found_mask])
        return output.view(*item_ids.shape, int(self.embedding_dim))

    def _row_indices_for_item_ids(self, item_ids: torch.Tensor) -> torch.Tensor:
        item_ids_cpu = item_ids.detach().to(dtype=torch.long, device="cpu").reshape(-1)
        valid_mask = (item_ids_cpu >= 0) & (item_ids_cpu <= int(self.max_item_id))
        if not bool(valid_mask.any()):
            return torch.empty((0,), dtype=torch.long)
        row_indices = self.index_by_item_id[item_ids_cpu[valid_mask]]
        return torch.unique(row_indices[row_indices >= 0])

    def load_neighbor_cache(self, cache_path: str | Path) -> bool:
        path = Path(cache_path).expanduser().resolve()
        if not path.exists():
            return False
        payload = torch.load(path, map_location="cpu")
        neighbor_item_ids = payload.get("neighbor_item_ids") if isinstance(payload, dict) else None
        item_id_by_index = payload.get("item_id_by_index") if isinstance(payload, dict) else None
        if not isinstance(neighbor_item_ids, torch.Tensor) or not isinstance(item_id_by_index, torch.Tensor):
            return False
        if int(payload.get("item_count", -1)) != int(self.item_count):
            return False
        if int(payload.get("embedding_dim", -1)) != int(self.embedding_dim):
            return False
        if tuple(neighbor_item_ids.shape)[0] != int(self.item_count) or neighbor_item_ids.ndim != 2:
            return False
        if item_id_by_index.shape != self.item_id_by_index.shape or not bool(torch.equal(item_id_by_index.to(dtype=torch.long), self.item_id_by_index)):
            return False
        self.neighbor_item_ids = neighbor_item_ids.to(dtype=torch.long, device="cpu").contiguous()
        return True

    def save_neighbor_cache(self, cache_path: str | Path) -> None:
        if self.neighbor_item_ids is None:
            raise ValueError("neighbor_item_ids is not built.")
        path = Path(cache_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "item_id_by_index": self.item_id_by_index,
                "neighbor_item_ids": self.neighbor_item_ids,
                "neighbor_count": int(self.neighbor_item_ids.shape[1]),
                "embedding_dim": int(self.embedding_dim),
                "item_count": int(self.item_count),
            },
            path,
        )

    def build_neighbor_cache(
        self,
        *,
        neighbor_count: int,
        batch_size: int = 1024,
        device: str = "cuda",
        cache_path: str | Path | None = None,
    ) -> None:
        neighbor_count = max(1, int(neighbor_count))
        batch_size = max(1, int(batch_size))
        build_device = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")
        embedding_dtype = torch.float16 if build_device.type == "cuda" else torch.float32
        normalized_embeddings = F.normalize(self.embeddings.to(device=build_device, dtype=embedding_dtype), p=2.0, dim=-1, eps=1e-12)
        output = torch.empty((int(self.item_count), neighbor_count), dtype=torch.long)
        top_k = min(neighbor_count, max(1, int(self.item_count) - 1))
        started_at = time.monotonic()
        for start in range(0, int(self.item_count), batch_size):
            stop = min(start + batch_size, int(self.item_count))
            similarities = torch.matmul(normalized_embeddings[start:stop], normalized_embeddings.T)
            similarities[
                torch.arange(stop - start, device=build_device),
                torch.arange(start, stop, device=build_device),
            ] = torch.finfo(similarities.dtype).min
            neighbor_rows = torch.topk(similarities, k=top_k, dim=-1).indices.cpu()
            if top_k < neighbor_count:
                padding = neighbor_rows[:, -1:].expand(-1, neighbor_count - top_k)
                neighbor_rows = torch.cat([neighbor_rows, padding], dim=1)
            output[start:stop] = self.item_id_by_index.index_select(0, neighbor_rows.reshape(-1)).view(stop - start, neighbor_count)
            if start == 0 or stop == int(self.item_count) or stop % max(batch_size * 20, 1) == 0:
                LOGGER.info(
                    "Embedding neighbor cache build progress: rows=%d/%d neighbor_count=%d elapsed=%.1fs",
                    stop,
                    int(self.item_count),
                    neighbor_count,
                    time.monotonic() - started_at,
                )
        self.neighbor_item_ids = output.contiguous()
        if cache_path is not None:
            self.save_neighbor_cache(cache_path)

    def nearest_item_ids(self, item_ids: torch.Tensor, k: int) -> torch.Tensor:
        if int(k) <= 0 or int(item_ids.numel()) == 0:
            return torch.empty((0,), dtype=torch.long)
        row_indices = self._row_indices_for_item_ids(item_ids)
        if int(row_indices.numel()) == 0:
            return torch.empty((0,), dtype=torch.long)
        if self.neighbor_item_ids is not None:
            neighbor_ids = self.neighbor_item_ids.index_select(0, row_indices).reshape(-1)
            self_ids = self.item_id_by_index.index_select(0, row_indices)
            keep_mask = neighbor_ids > 0
            if bool(keep_mask.any()):
                keep_mask = keep_mask & ~neighbor_ids.unsqueeze(1).eq(self_ids.unsqueeze(0)).any(dim=1)
            neighbor_ids = torch.unique(neighbor_ids[keep_mask])
            if int(neighbor_ids.numel()) > int(k):
                neighbor_ids = neighbor_ids[torch.randperm(int(neighbor_ids.numel()), dtype=torch.long)[: int(k)]]
            return neighbor_ids.to(dtype=torch.long)

        normalized_embeddings = F.normalize(self.embeddings.float(), p=2.0, dim=-1, eps=1e-12)
        query_embeddings = normalized_embeddings.index_select(0, row_indices)
        top_k = min(int(k) + 1, int(self.item_count))
        neighbor_rows = torch.topk(torch.matmul(query_embeddings, normalized_embeddings.T), k=top_k, dim=-1).indices.reshape(-1)
        neighbor_rows = torch.unique(neighbor_rows)
        self_rows = torch.zeros(int(self.item_count), dtype=torch.bool)
        self_rows[row_indices] = True
        neighbor_rows = neighbor_rows[~self_rows[neighbor_rows]]
        if int(neighbor_rows.numel()) > int(k):
            neighbor_rows = neighbor_rows[torch.randperm(int(neighbor_rows.numel()), dtype=torch.long)[: int(k)]]
        return self.item_id_by_index.index_select(0, neighbor_rows).to(dtype=torch.long)

    def lookup_candidates(self, item_ids: list[int] | tuple[int, ...]) -> tuple[list[int], torch.Tensor]:
        if not item_ids:
            return [], torch.zeros((0, int(self.embedding_dim)), dtype=self.embeddings.dtype)
        candidate_tensor = torch.tensor([int(item_id) for item_id in item_ids], dtype=torch.long)
        candidate_embeddings = self.lookup(candidate_tensor)
        valid_mask = candidate_embeddings.abs().sum(dim=-1) > 0
        if not bool(valid_mask.any()):
            return [], torch.zeros((0, int(self.embedding_dim)), dtype=self.embeddings.dtype)
        valid_ids = candidate_tensor[valid_mask].tolist()
        valid_embeddings = candidate_embeddings[valid_mask]
        return [int(item_id) for item_id in valid_ids], valid_embeddings
