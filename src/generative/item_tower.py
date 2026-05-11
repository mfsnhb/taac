from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.item_feature.io import DenseEmbeddingStore, ItemSparseFeatureStore


STABLE_ITEM_FEATURE_IDS: tuple[str, ...] = (
    "100",
    "117",
    "118",
    "101",
    "102",
    "119",
    "120",
    "114",
    "112",
    "121",
    "115",
    "122",
    "116",
)
FINALIST_ITEM_FEATURE_IDS = STABLE_ITEM_FEATURE_IDS
TOKENIZER_ITEM_FEATURE_IDS = STABLE_ITEM_FEATURE_IDS
RETRIEVAL_ITEM_FEATURE_IDS = STABLE_ITEM_FEATURE_IDS


def _hash_positive_ids(values: torch.Tensor, bucket_size: int) -> torch.Tensor:
    if bucket_size <= 1:
        return torch.zeros_like(values, dtype=torch.long)
    values = values.to(dtype=torch.long)
    hashed = torch.remainder(values.abs(), bucket_size - 1) + 1
    return torch.where(values > 0, hashed, torch.zeros_like(hashed))


def _lookup_rows(
    *,
    source_item_ids: torch.Tensor,
    source_matrix: torch.Tensor,
    requested_item_ids: torch.Tensor,
) -> torch.Tensor:
    requested_cpu = requested_item_ids.detach().to(device="cpu", dtype=torch.long)
    flat = requested_cpu.reshape(-1)
    output_shape = (*requested_cpu.shape, int(source_matrix.shape[-1]))
    output = torch.zeros((int(flat.numel()), int(source_matrix.shape[-1])), dtype=source_matrix.dtype)
    if int(flat.numel()) == 0 or int(source_item_ids.numel()) == 0:
        return output.view(output_shape)

    positions = torch.searchsorted(source_item_ids, flat.clamp(min=0, max=max(0, int(source_item_ids[-1].item()))))
    in_range = positions < int(source_item_ids.numel())
    if bool(in_range.any()):
        valid_rows = torch.nonzero(in_range, as_tuple=False).squeeze(-1)
        valid_positions = positions.index_select(0, valid_rows)
        equal_mask = source_item_ids.index_select(0, valid_positions).eq(flat.index_select(0, valid_rows))
        if bool(equal_mask.any()):
            matched_rows = valid_rows.index_select(0, torch.nonzero(equal_mask, as_tuple=False).squeeze(-1))
            matched_positions = valid_positions.index_select(0, torch.nonzero(equal_mask, as_tuple=False).squeeze(-1))
            output[matched_rows] = source_matrix.index_select(0, matched_positions)
    return output.view(output_shape)


@dataclass(slots=True)
class ItemFeatureLookup:
    feature_ids: tuple[str, ...]
    feature_vocab_sizes: tuple[int, ...]
    item_ids: torch.Tensor
    feature_matrix: torch.Tensor
    max_item_id: int
    mm81_item_ids: torch.Tensor | None = None
    mm81_embeddings: torch.Tensor | None = None
    mm82_item_ids: torch.Tensor | None = None
    mm82_embeddings: torch.Tensor | None = None
    context_feature_ids: tuple[str, ...] = ()
    context_feature_vocab_sizes: tuple[int, ...] = ()
    context_feature_matrix: torch.Tensor | None = None

    @classmethod
    def from_sparse_store(
        cls,
        store: ItemSparseFeatureStore,
        *,
        feature_vocab_sizes: tuple[int, ...],
        mm81_store: DenseEmbeddingStore | None = None,
        mm82_store: DenseEmbeddingStore | None = None,
    ) -> ItemFeatureLookup:
        item_ids = torch.from_numpy(np.asarray(store.item_ids, dtype=np.int64)).to(dtype=torch.long).contiguous()
        feature_matrix = torch.from_numpy(np.asarray(store.feature_matrix, dtype=np.int64)).to(dtype=torch.long).contiguous()
        max_item_id = int(item_ids.max().item()) if int(item_ids.numel()) > 0 else 0
        return cls(
            feature_ids=tuple(str(feature_id) for feature_id in store.feature_ids),
            feature_vocab_sizes=tuple(int(size) for size in feature_vocab_sizes),
            item_ids=item_ids,
            feature_matrix=feature_matrix,
            max_item_id=max_item_id,
            mm81_item_ids=_store_item_ids(mm81_store),
            mm81_embeddings=_store_embeddings(mm81_store),
            mm82_item_ids=_store_item_ids(mm82_store),
            mm82_embeddings=_store_embeddings(mm82_store),
        )

    def with_context_features(
        self,
        *,
        context_feature_ids: tuple[str, ...],
        context_feature_vocab_sizes: tuple[int, ...],
        context_feature_matrix: torch.Tensor,
    ) -> ItemFeatureLookup:
        return ItemFeatureLookup(
            feature_ids=self.feature_ids,
            feature_vocab_sizes=self.feature_vocab_sizes,
            item_ids=self.item_ids,
            feature_matrix=self.feature_matrix,
            max_item_id=self.max_item_id,
            mm81_item_ids=self.mm81_item_ids,
            mm81_embeddings=self.mm81_embeddings,
            mm82_item_ids=self.mm82_item_ids,
            mm82_embeddings=self.mm82_embeddings,
            context_feature_ids=tuple(context_feature_ids),
            context_feature_vocab_sizes=tuple(int(size) for size in context_feature_vocab_sizes),
            context_feature_matrix=context_feature_matrix.to(dtype=torch.long).contiguous(),
        )

    @property
    def feature_count(self) -> int:
        return len(self.feature_ids)

    @property
    def context_feature_count(self) -> int:
        return len(self.context_feature_ids)

    @property
    def mm81_dim(self) -> int:
        return 0 if self.mm81_embeddings is None else int(self.mm81_embeddings.shape[-1])

    @property
    def mm82_dim(self) -> int:
        return 0 if self.mm82_embeddings is None else int(self.mm82_embeddings.shape[-1])

    def lookup(self, item_ids: torch.Tensor) -> torch.Tensor:
        return _lookup_rows(
            source_item_ids=self.item_ids,
            source_matrix=self.feature_matrix,
            requested_item_ids=item_ids,
        ).to(dtype=torch.long)

    def lookup_mm81(self, item_ids: torch.Tensor) -> torch.Tensor | None:
        if self.mm81_item_ids is None or self.mm81_embeddings is None:
            return None
        return _lookup_rows(
            source_item_ids=self.mm81_item_ids,
            source_matrix=self.mm81_embeddings,
            requested_item_ids=item_ids,
        ).to(dtype=torch.float32)

    def lookup_mm82(self, item_ids: torch.Tensor) -> torch.Tensor | None:
        if self.mm82_item_ids is None or self.mm82_embeddings is None:
            return None
        return _lookup_rows(
            source_item_ids=self.mm82_item_ids,
            source_matrix=self.mm82_embeddings,
            requested_item_ids=item_ids,
        ).to(dtype=torch.float32)

    def lookup_context(self, item_ids: torch.Tensor) -> torch.Tensor | None:
        if self.context_feature_matrix is None or self.context_feature_count == 0:
            return None
        return _lookup_rows(
            source_item_ids=self.item_ids,
            source_matrix=self.context_feature_matrix,
            requested_item_ids=item_ids,
        ).to(dtype=torch.long)

    def lookup_batch(self, item_ids: torch.Tensor, *, device: torch.device | str | None = None) -> dict[str, torch.Tensor]:
        target_device = item_ids.device if device is None else torch.device(device)
        output: dict[str, torch.Tensor] = {
            "item_ids": item_ids.to(device=target_device, dtype=torch.long),
            "item_feature_ids": self.lookup(item_ids).to(device=target_device, dtype=torch.long),
        }
        mm81 = self.lookup_mm81(item_ids)
        if mm81 is not None:
            output["item_mm81_embeddings"] = mm81.to(device=target_device, dtype=torch.float32)
        mm82 = self.lookup_mm82(item_ids)
        if mm82 is not None:
            output["item_mm82_embeddings"] = mm82.to(device=target_device, dtype=torch.float32)
        context = self.lookup_context(item_ids)
        if context is not None:
            output["item_context_feature_ids"] = context.to(device=target_device, dtype=torch.long)
        return output


def _store_item_ids(store: DenseEmbeddingStore | None) -> torch.Tensor | None:
    if store is None:
        return None
    return torch.from_numpy(np.asarray(store.item_ids, dtype=np.int64)).to(dtype=torch.long).contiguous()


def _store_embeddings(store: DenseEmbeddingStore | None) -> torch.Tensor | None:
    if store is None:
        return None
    return torch.from_numpy(np.asarray(store.embeddings, dtype=np.float32)).to(dtype=torch.float32).contiguous()


class _ItemTowerBranch(torch.nn.Module):
    def __init__(
        self,
        *,
        all_feature_ids: tuple[str, ...],
        selected_feature_ids: tuple[str, ...],
        feature_vocab_sizes: tuple[int, ...],
        output_dim: int,
        sparse_base_dim: int,
        feature_hash_size: int | None,
        dropout: float,
        use_item_id_embedding: bool,
        item_id_dim: int,
        item_hash_size: int,
        mm81_input_dim: int,
        mm82_input_dim: int,
        context_feature_vocab_sizes: tuple[int, ...] = (),
        context_feature_dim: int = 32,
        mm_projection_dim: int,
        cross_feature_pairs: tuple[tuple[str, str], ...] = (),
        cross_hash_size: int = 200_003,
        cross_dim: int | None = None,
        normalize_output: bool = True,
    ) -> None:
        super().__init__()
        self.all_feature_ids = tuple(str(feature_id) for feature_id in all_feature_ids)
        self.selected_feature_ids = tuple(str(feature_id) for feature_id in selected_feature_ids)
        self.feature_vocab_sizes = tuple(int(size) for size in feature_vocab_sizes)
        self.output_dim = int(output_dim)
        self.use_item_id_embedding = bool(use_item_id_embedding) and int(item_id_dim) > 0
        self.item_id_dim = max(0, int(item_id_dim))
        self.item_hash_size = max(2, int(item_hash_size))
        self.mm81_input_dim = max(0, int(mm81_input_dim))
        self.mm82_input_dim = max(0, int(mm82_input_dim))
        self.context_feature_vocab_sizes = tuple(int(size) for size in context_feature_vocab_sizes)
        self.context_feature_dim = max(1, int(context_feature_dim))
        self.mm_projection_dim = max(1, int(mm_projection_dim))
        self.cross_hash_size = max(2, int(cross_hash_size))
        self.feature_hash_size = None if feature_hash_size is None else max(2, int(feature_hash_size))
        self.cross_dim = max(1, int(cross_dim if cross_dim is not None else sparse_base_dim))
        self.normalize_output = bool(normalize_output)

        feature_index = {feature_id: idx for idx, feature_id in enumerate(self.all_feature_ids)}
        self.selected_indices = []
        self.selected_vocab_sizes = []
        for feature_id in self.selected_feature_ids:
            if feature_id not in feature_index:
                raise ValueError(f"Selected item feature {feature_id!r} is not available in all_feature_ids.")
            idx = feature_index[feature_id]
            self.selected_indices.append(idx)
            self.selected_vocab_sizes.append(int(self.feature_vocab_sizes[idx]))

        self.item_embedding = (
            torch.nn.Embedding(self.item_hash_size, self.item_id_dim, padding_idx=0)
            if self.use_item_id_embedding
            else None
        )

        self.feature_embeddings = torch.nn.ModuleList()
        self.feature_dims: list[int] = []
        self.feature_embedding_sizes: list[int] = []
        self.feature_uses_hash: list[bool] = []
        half_dim_fields = {"100", "101", "112", "114", "116"}
        for feature_id, vocab_size in zip(self.selected_feature_ids, self.selected_vocab_sizes):
            dim = max(1, int(sparse_base_dim) // 2) if feature_id in half_dim_fields else max(1, int(sparse_base_dim))
            full_embedding_size = max(1, int(vocab_size)) + 1
            embedding_size = full_embedding_size
            if self.feature_hash_size is not None:
                embedding_size = min(embedding_size, self.feature_hash_size)
            self.feature_dims.append(int(dim))
            self.feature_embedding_sizes.append(int(embedding_size))
            self.feature_uses_hash.append(int(embedding_size) < int(full_embedding_size))
            self.feature_embeddings.append(torch.nn.Embedding(int(embedding_size), int(dim), padding_idx=0))

        self.cross_pairs = tuple((str(left), str(right)) for left, right in cross_feature_pairs)
        self.cross_pair_indices = []
        for left, right in self.cross_pairs:
            if left not in feature_index or right not in feature_index:
                continue
            self.cross_pair_indices.append((feature_index[left], feature_index[right]))
        self.cross_embeddings = torch.nn.ModuleList(
            torch.nn.Embedding(self.cross_hash_size, self.cross_dim, padding_idx=0)
            for _ in self.cross_pair_indices
        )
        self.context_embeddings = torch.nn.ModuleList(
            torch.nn.Embedding(max(1, int(vocab_size)) + 1, self.context_feature_dim, padding_idx=0)
            for vocab_size in self.context_feature_vocab_sizes
        )

        self.mm81_projection = self._build_mm_projection(self.mm81_input_dim)
        self.mm82_projection = self._build_mm_projection(self.mm82_input_dim)

        input_dim = 0
        if self.item_embedding is not None:
            input_dim += self.item_id_dim
        input_dim += sum(self.feature_dims)
        input_dim += len(self.context_embeddings) * self.context_feature_dim
        input_dim += len(self.cross_embeddings) * self.cross_dim
        if self.mm81_projection is not None:
            input_dim += self.mm_projection_dim
        if self.mm82_projection is not None:
            input_dim += self.mm_projection_dim
        if input_dim <= 0:
            raise ValueError("Item tower branch requires at least one input feature.")

        self.output_mlp = torch.nn.Sequential(
            torch.nn.LayerNorm(input_dim),
            torch.nn.Linear(input_dim, int(output_dim) * 2),
            torch.nn.GELU(),
            torch.nn.Dropout(float(dropout)),
            torch.nn.Linear(int(output_dim) * 2, int(output_dim)),
        )

    def _build_mm_projection(self, input_dim: int) -> torch.nn.Module | None:
        if int(input_dim) <= 0:
            return None
        return torch.nn.Sequential(
            torch.nn.LayerNorm(int(input_dim)),
            torch.nn.Linear(int(input_dim), self.mm_projection_dim),
            torch.nn.GELU(),
        )

    def _cross_ids(self, item_feature_ids: torch.Tensor, left_idx: int, right_idx: int) -> torch.Tensor:
        left = item_feature_ids[..., int(left_idx)].to(dtype=torch.long)
        right = item_feature_ids[..., int(right_idx)].to(dtype=torch.long)
        valid = (left > 0) & (right > 0)
        crossed = torch.remainder(left * 1_000_003 + right, self.cross_hash_size - 1) + 1
        return torch.where(valid, crossed, torch.zeros_like(crossed))

    def forward(
        self,
        *,
        item_ids: torch.Tensor,
        item_feature_ids: torch.Tensor,
        item_context_feature_ids: torch.Tensor | None = None,
        item_mm81_embeddings: torch.Tensor | None = None,
        item_mm82_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        item_ids = item_ids.to(dtype=torch.long)
        item_feature_ids = item_feature_ids.to(device=item_ids.device, dtype=torch.long)
        pieces: list[torch.Tensor] = []

        if self.item_embedding is not None:
            pieces.append(self.item_embedding(_hash_positive_ids(item_ids, self.item_hash_size)))

        if item_feature_ids.shape[-1] != len(self.all_feature_ids):
            raise ValueError(
                f"Expected item_feature_ids last dim={len(self.all_feature_ids)}, got {item_feature_ids.shape[-1]}"
            )
        for embedding, source_idx, vocab_size, embedding_size, uses_hash in zip(
            self.feature_embeddings,
            self.selected_indices,
            self.selected_vocab_sizes,
            self.feature_embedding_sizes,
            self.feature_uses_hash,
        ):
            raw_values = item_feature_ids[..., int(source_idx)]
            if uses_hash:
                feature_values = _hash_positive_ids(raw_values, int(embedding_size))
            else:
                feature_values = raw_values.clamp(min=0, max=max(1, int(vocab_size)))
            pieces.append(embedding(feature_values))

        if self.context_embeddings:
            if item_context_feature_ids is None:
                context_values = torch.zeros(
                    (*item_ids.shape, len(self.context_embeddings)),
                    device=item_ids.device,
                    dtype=torch.long,
                )
            else:
                context_values = item_context_feature_ids.to(device=item_ids.device, dtype=torch.long)
            if context_values.shape[-1] != len(self.context_embeddings):
                raise ValueError(
                    f"Expected item_context_feature_ids last dim={len(self.context_embeddings)}, "
                    f"got {context_values.shape[-1]}"
                )
            for context_idx, (embedding, vocab_size) in enumerate(
                zip(self.context_embeddings, self.context_feature_vocab_sizes)
            ):
                pieces.append(embedding(context_values[..., int(context_idx)].clamp(min=0, max=max(1, int(vocab_size)))))

        for embedding, (left_idx, right_idx) in zip(self.cross_embeddings, self.cross_pair_indices):
            pieces.append(embedding(self._cross_ids(item_feature_ids, left_idx, right_idx)))

        if self.mm81_projection is not None:
            if item_mm81_embeddings is None:
                mm81 = torch.zeros((*item_ids.shape, self.mm81_input_dim), device=item_ids.device, dtype=torch.float32)
            else:
                mm81 = item_mm81_embeddings.to(device=item_ids.device, dtype=torch.float32)
            pieces.append(self.mm81_projection(mm81))

        if self.mm82_projection is not None:
            if item_mm82_embeddings is None:
                mm82 = torch.zeros((*item_ids.shape, self.mm82_input_dim), device=item_ids.device, dtype=torch.float32)
            else:
                mm82 = item_mm82_embeddings.to(device=item_ids.device, dtype=torch.float32)
            pieces.append(self.mm82_projection(mm82))

        output = self.output_mlp(torch.cat(pieces, dim=-1))
        if self.normalize_output:
            output = F.normalize(output, p=2.0, dim=-1, eps=1e-12)
        return output


class TrainableItemTower(torch.nn.Module):
    def __init__(
        self,
        *,
        max_item_id: int,
        feature_ids: tuple[str, ...],
        feature_vocab_sizes: tuple[int, ...],
        output_dim: int,
        item_id_dim: int,
        sparse_base_dim: int,
        feature_hash_size: int | None = None,
        item_hash_size: int = 1_000_003,
        dropout: float = 0.1,
        use_item_id_embedding: bool = True,
        normalize_output: bool = True,
        tokenizer_feature_ids: tuple[str, ...] = TOKENIZER_ITEM_FEATURE_IDS,
        retrieval_feature_ids: tuple[str, ...] = RETRIEVAL_ITEM_FEATURE_IDS,
        tokenizer_mm81_dim: int = 0,
        retrieval_mm81_dim: int = 0,
        retrieval_mm82_dim: int = 0,
        context_feature_vocab_sizes: tuple[int, ...] = (),
        context_feature_dim: int = 32,
        mm_projection_dim: int = 128,
        retrieval_cross_feature_pairs: tuple[tuple[str, str], ...] = (),
        retrieval_cross_hash_size: int = 200_003,
        retrieval_cross_dim: int | None = None,
        include_tokenizer_tower: bool = True,
        include_retrieval_tower: bool = True,
    ) -> None:
        super().__init__()
        if len(feature_ids) != len(feature_vocab_sizes):
            raise ValueError("feature_ids and feature_vocab_sizes must have the same length.")
        if not include_tokenizer_tower and not include_retrieval_tower:
            raise ValueError("TrainableItemTower requires at least one enabled branch.")
        self.feature_ids = tuple(str(feature_id) for feature_id in feature_ids)
        self.feature_vocab_sizes = tuple(int(size) for size in feature_vocab_sizes)
        self.output_dim = int(output_dim)
        self.max_item_id = max(1, int(max_item_id))

        self.tokenizer_tower = None
        if include_tokenizer_tower:
            self.tokenizer_tower = _ItemTowerBranch(
                all_feature_ids=self.feature_ids,
                selected_feature_ids=tuple(str(feature_id) for feature_id in tokenizer_feature_ids),
                feature_vocab_sizes=self.feature_vocab_sizes,
                output_dim=int(output_dim),
                sparse_base_dim=int(sparse_base_dim),
                feature_hash_size=feature_hash_size,
                dropout=float(dropout),
                use_item_id_embedding=False,
                item_id_dim=0,
                item_hash_size=int(item_hash_size),
                mm81_input_dim=int(tokenizer_mm81_dim),
                mm82_input_dim=0,
                mm_projection_dim=int(mm_projection_dim),
                cross_feature_pairs=(),
                normalize_output=bool(normalize_output),
            )
        self.retrieval_tower = None
        if include_retrieval_tower:
            self.retrieval_tower = _ItemTowerBranch(
                all_feature_ids=self.feature_ids,
                selected_feature_ids=tuple(str(feature_id) for feature_id in retrieval_feature_ids),
                feature_vocab_sizes=self.feature_vocab_sizes,
                output_dim=int(output_dim),
                sparse_base_dim=int(sparse_base_dim),
                feature_hash_size=feature_hash_size,
                dropout=float(dropout),
                use_item_id_embedding=bool(use_item_id_embedding),
                item_id_dim=int(item_id_dim),
                item_hash_size=int(item_hash_size),
                mm81_input_dim=int(retrieval_mm81_dim),
                mm82_input_dim=int(retrieval_mm82_dim),
                context_feature_vocab_sizes=tuple(int(size) for size in context_feature_vocab_sizes),
                context_feature_dim=int(context_feature_dim),
                mm_projection_dim=int(mm_projection_dim),
                cross_feature_pairs=tuple((str(left), str(right)) for left, right in retrieval_cross_feature_pairs),
                cross_hash_size=int(retrieval_cross_hash_size),
                cross_dim=retrieval_cross_dim,
                normalize_output=bool(normalize_output),
            )

    def embed_tokenizer(
        self,
        *,
        item_ids: torch.Tensor,
        item_feature_ids: torch.Tensor,
        item_mm81_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.tokenizer_tower is None:
            raise RuntimeError("Tokenizer item tower is not part of this model.")
        return self.tokenizer_tower(
            item_ids=item_ids,
            item_feature_ids=item_feature_ids,
            item_mm81_embeddings=item_mm81_embeddings,
        )

    def embed_retrieval(
        self,
        *,
        item_ids: torch.Tensor,
        item_feature_ids: torch.Tensor,
        item_context_feature_ids: torch.Tensor | None = None,
        item_mm81_embeddings: torch.Tensor | None = None,
        item_mm82_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.retrieval_tower is None:
            raise RuntimeError("Retrieval item tower is not part of this model.")
        return self.retrieval_tower(
            item_ids=item_ids,
            item_feature_ids=item_feature_ids,
            item_context_feature_ids=item_context_feature_ids,
            item_mm81_embeddings=item_mm81_embeddings,
            item_mm82_embeddings=item_mm82_embeddings,
        )

    def forward(
        self,
        *,
        item_ids: torch.Tensor,
        item_feature_ids: torch.Tensor,
        item_context_feature_ids: torch.Tensor | None = None,
        item_mm81_embeddings: torch.Tensor | None = None,
        item_mm82_embeddings: torch.Tensor | None = None,
        tower: str = "retrieval",
    ) -> torch.Tensor:
        tower_name = str(tower).strip().lower()
        if tower_name == "tokenizer":
            return self.embed_tokenizer(
                item_ids=item_ids,
                item_feature_ids=item_feature_ids,
                item_mm81_embeddings=item_mm81_embeddings,
            )
        if tower_name == "retrieval":
            return self.embed_retrieval(
                item_ids=item_ids,
                item_feature_ids=item_feature_ids,
                item_context_feature_ids=item_context_feature_ids,
                item_mm81_embeddings=item_mm81_embeddings,
                item_mm82_embeddings=item_mm82_embeddings,
            )
        raise ValueError(f"Unsupported item tower branch: {tower!r}")


def embed_item_ids_with_tower(
    *,
    model: torch.nn.Module,
    item_feature_lookup: ItemFeatureLookup,
    item_ids: torch.Tensor,
    tower: str = "retrieval",
) -> torch.Tensor:
    feature_batch = item_feature_lookup.lookup_batch(item_ids, device=item_ids.device)
    return model.embed_item_ids(
        item_ids=feature_batch["item_ids"],
        item_feature_ids=feature_batch["item_feature_ids"],
        item_context_feature_ids=feature_batch.get("item_context_feature_ids") if str(tower) == "retrieval" else None,
        item_mm81_embeddings=feature_batch.get("item_mm81_embeddings"),
        item_mm82_embeddings=feature_batch.get("item_mm82_embeddings"),
        tower=tower,
    )
