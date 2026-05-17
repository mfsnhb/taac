from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.generative.item_tower import TrainableItemTower


def _hash_positive_ids(values: torch.Tensor, bucket_size: int) -> torch.Tensor:
    if bucket_size <= 1:
        return torch.zeros_like(values, dtype=torch.long)
    values = values.to(dtype=torch.long)
    hashed = torch.remainder(values.abs(), bucket_size - 1) + 1
    return torch.where(values > 0, hashed, torch.zeros_like(hashed))


def _build_user_token_embedding_from_tables(
    *,
    user_id_embedding: torch.nn.Embedding,
    user_sparse_embeddings: torch.nn.ModuleList,
    user_array_embeddings: torch.nn.ModuleList,
    user_hash_size: int,
    user_feature_hash_size: int,
    user_id: torch.Tensor,
    user_sparse: torch.Tensor | None = None,
    user_array: torch.Tensor | None = None,
    user_array_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    user_id_hashed = _hash_positive_ids(user_id.to(dtype=torch.long), int(user_hash_size))
    user_token = user_id_embedding(user_id_hashed)

    if len(user_sparse_embeddings) > 0 and isinstance(user_sparse, torch.Tensor):
        feature_count = min(int(user_sparse.shape[1]), len(user_sparse_embeddings))
        for feature_idx in range(feature_count):
            hashed = _hash_positive_ids(user_sparse[:, feature_idx], int(user_feature_hash_size))
            user_token = user_token + user_sparse_embeddings[feature_idx](hashed)

    if (
        len(user_array_embeddings) > 0
        and isinstance(user_array, torch.Tensor)
        and isinstance(user_array_mask, torch.Tensor)
    ):
        feature_count = min(int(user_array.shape[1]), len(user_array_embeddings))
        for feature_idx in range(feature_count):
            feature_ids = user_array[:, feature_idx, :]
            feature_mask = user_array_mask[:, feature_idx, :].to(dtype=torch.bool)
            hashed = _hash_positive_ids(feature_ids, int(user_feature_hash_size))
            feature_embedding = user_array_embeddings[feature_idx](hashed)
            masked = feature_embedding * feature_mask.unsqueeze(-1).to(feature_embedding.dtype)
            valid_count = feature_mask.sum(dim=1, keepdim=True).clamp(min=1).to(feature_embedding.dtype)
            pooled = masked.sum(dim=1) / valid_count
            pooled = torch.where(feature_mask.any(dim=1, keepdim=True), pooled, torch.zeros_like(pooled))
            user_token = user_token + pooled
    return user_token


@dataclass(slots=True)
class EncodedStates:
    hidden_states: torch.Tensor
    layer_hidden_states: tuple[torch.Tensor, ...]
    query_embeddings: torch.Tensor
    non_sequence_hidden_states: torch.Tensor
    non_sequence_layer_hidden_states: tuple[torch.Tensor, ...]
    non_sequence_query_embeddings: torch.Tensor


@dataclass(slots=True)
class ModelOutput:
    hidden_states: torch.Tensor
    layer_hidden_states: tuple[torch.Tensor, ...]
    query_embeddings: torch.Tensor
    sid_logits_by_level: tuple[torch.Tensor, ...]


class ResidualCrossAttentionBlock(torch.nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.query_norm = torch.nn.LayerNorm(int(hidden_size))
        self.key_value_norm = torch.nn.LayerNorm(int(hidden_size))
        self.attention = torch.nn.MultiheadAttention(
            embed_dim=int(hidden_size),
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.dropout = torch.nn.Dropout(float(dropout))

    def forward(
        self,
        query_states: torch.Tensor,
        key_value_states: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized_query = self.query_norm(query_states)
        normalized_key_value = self.key_value_norm(key_value_states)
        attention_output, _ = self.attention(
            normalized_query,
            normalized_key_value,
            normalized_key_value,
            attn_mask=attention_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return query_states + self.dropout(attention_output)


class HierarchicalSidAttentionHead(torch.nn.Module):
    def __init__(
        self,
        *,
        sid_class_sizes: tuple[int, ...],
        hidden_size: int,
        num_heads: int,
        dropout: float,
        num_backbone_layers: int,
    ) -> None:
        super().__init__()
        del num_heads, dropout, num_backbone_layers
        self.sid_class_sizes = tuple(int(size) for size in sid_class_sizes)
        self.num_sid_levels = len(self.sid_class_sizes)
        self.hidden_size = int(hidden_size)

        self.sid_prefix_embedding = torch.nn.Embedding(max(self.sid_class_sizes), int(hidden_size) * 2)
        self.sid_output_norms = torch.nn.ModuleList(
            torch.nn.LayerNorm(int(hidden_size)) for _ in range(self.num_sid_levels)
        )
        self.sid_output_projections = torch.nn.ModuleList(
            torch.nn.Linear(int(hidden_size), int(class_size)) for class_size in self.sid_class_sizes
        )
        self.sid_query_projections = torch.nn.ModuleList(
            torch.nn.Linear(int(hidden_size) * 3, int(hidden_size))
            for _ in range(max(0, self.num_sid_levels - 1))
        )

    def _build_prefix_embedding(
        self,
        *,
        sid_prefix_values: torch.Tensor,
        level: int,
    ) -> torch.Tensor:
        prefix_embedding: torch.Tensor | None = None
        for previous_level in range(int(level)):
            class_size = int(self.sid_class_sizes[previous_level])
            sid_values = sid_prefix_values[..., previous_level].clamp(min=0, max=class_size - 1)
            current_embedding = self.sid_prefix_embedding(sid_values)
            prefix_embedding = current_embedding if prefix_embedding is None else prefix_embedding + current_embedding
        if prefix_embedding is None:
            raise ValueError(f"Prefix embedding requested for level={level} without any previous SID levels.")
        return prefix_embedding

    def _build_conditioned_query(
        self,
        *,
        base_hidden_states: torch.Tensor,
        sid_prefix_values: torch.Tensor,
        level: int,
    ) -> torch.Tensor:
        prefix_embedding = self._build_prefix_embedding(
            sid_prefix_values=sid_prefix_values,
            level=int(level),
        )
        if base_hidden_states.dim() == 3 and prefix_embedding.dim() == 2:
            prefix_embedding = prefix_embedding.unsqueeze(1).expand(-1, base_hidden_states.shape[1], -1)
        conditioned_query = torch.cat([prefix_embedding, base_hidden_states], dim=-1)
        return F.gelu(self.sid_query_projections[int(level) - 1](conditioned_query))

    def compute_train_logits(
        self,
        *,
        final_hidden_states: torch.Tensor,
        layer_hidden_states: tuple[torch.Tensor, ...],
        event_mask: torch.Tensor,
        target_sid_values: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        del layer_hidden_states, event_mask
        logits: list[torch.Tensor] = []
        sid1_hidden = self.sid_output_norms[0](final_hidden_states)
        logits.append(self.sid_output_projections[0](sid1_hidden))
        for level in range(1, self.num_sid_levels):
            conditioned_query = self._build_conditioned_query(
                base_hidden_states=final_hidden_states,
                sid_prefix_values=target_sid_values,
                level=int(level),
            )
            conditioned_query = self.sid_output_norms[int(level)](conditioned_query)
            logits.append(self.sid_output_projections[int(level)](conditioned_query))
        return tuple(logits)

    def predict_level_logits(
        self,
        *,
        query_hidden: torch.Tensor,
        query_base_hidden: torch.Tensor,
        memory_hidden_states: tuple[torch.Tensor, ...],
        memory_mask: torch.Tensor,
        level: int,
        sid_prefix_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del memory_hidden_states, memory_mask
        if query_hidden.dim() == 2:
            query_hidden = query_hidden.unsqueeze(1)
        if query_base_hidden.dim() == 2:
            query_base_hidden = query_base_hidden.unsqueeze(1)

        if int(level) == 0:
            sid1_hidden = self.sid_output_norms[0](query_hidden)
            return self.sid_output_projections[0](sid1_hidden).squeeze(1)

        if sid_prefix_values is None or sid_prefix_values.shape[-1] < int(level):
            raise ValueError(f"sid_prefix_values must contain at least {level} levels for level={level} prediction.")

        conditioned_query = self._build_conditioned_query(
            base_hidden_states=query_base_hidden,
            sid_prefix_values=sid_prefix_values,
            level=int(level),
        )
        conditioned_query = self.sid_output_norms[int(level)](conditioned_query)
        return self.sid_output_projections[int(level)](conditioned_query).squeeze(1)


class RMSNorm(torch.nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(int(hidden_size)))
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.to(dtype=torch.float32).pow(2).mean(dim=-1, keepdim=True)
        normalized = hidden_states * torch.rsqrt(variance.to(dtype=hidden_states.dtype) + self.eps)
        return normalized * self.weight.to(dtype=hidden_states.dtype)


class FourierTimestampEncoding(torch.nn.Module):
    def __init__(self, hidden_size: int, num_bands: int = 16) -> None:
        super().__init__()
        self.num_bands = max(1, int(num_bands))
        self.projection = torch.nn.Linear(self.num_bands * 2, int(hidden_size))

    def forward(self, timestamp_ids: torch.Tensor) -> torch.Tensor:
        timestamp_values = timestamp_ids.to(dtype=torch.float32).unsqueeze(-1)
        frequencies = torch.exp(
            torch.linspace(
                math.log(1.0),
                math.log(8192.0),
                self.num_bands,
                device=timestamp_ids.device,
                dtype=torch.float32,
            )
        )
        angles = timestamp_values / frequencies
        encoding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.projection(encoding.to(dtype=self.projection.weight.dtype))


class RotaryPositionEmbedding(torch.nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int) -> None:
        super().__init__()
        rotary_dim = max(2, int(head_dim) // 2 * 2)
        rotary_dim = min(rotary_dim, int(head_dim) if int(head_dim) % 2 == 0 else int(head_dim) - 1)
        self.rotary_dim = max(0, rotary_dim)
        if self.rotary_dim == 0:
            self.register_buffer("cos_cached", torch.empty((0, 0), dtype=torch.float32), persistent=False)
            self.register_buffer("sin_cached", torch.empty((0, 0), dtype=torch.float32), persistent=False)
            return
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim))
        positions = torch.arange(max(1, int(max_seq_len)), dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", positions, inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.rotary_dim == 0:
            return values
        seq_len = int(values.shape[-2])
        cos = self.cos_cached[:seq_len].to(device=values.device, dtype=values.dtype).unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:seq_len].to(device=values.device, dtype=values.dtype).unsqueeze(0).unsqueeze(0)
        rotary = values[..., : self.rotary_dim]
        tail = values[..., self.rotary_dim :]
        even = rotary[..., 0::2]
        odd = rotary[..., 1::2]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
        return torch.cat([rotated, tail], dim=-1)


class GSTRelativeAttentionBias(torch.nn.Module):
    def __init__(
        self,
        *,
        num_heads: int,
        max_position_bucket: int,
        time_gap_bucket_count: int,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.max_position_bucket = max(1, int(max_position_bucket))
        self.time_gap_bucket_count = max(1, int(time_gap_bucket_count))
        self.position_bias = torch.nn.Embedding(self.max_position_bucket + 1, self.num_heads)
        self.time_gap_bias = torch.nn.Embedding(self.time_gap_bucket_count + 1, self.num_heads)

    def forward(
        self,
        *,
        sequence_length: int,
        event_timestamp_seconds: torch.Tensor,
    ) -> torch.Tensor:
        device = event_timestamp_seconds.device
        positions = torch.arange(int(sequence_length), device=device)
        relative_positions = (positions.unsqueeze(0) - positions.unsqueeze(1)).abs().clamp(max=self.max_position_bucket)
        bias = self.position_bias(relative_positions).permute(2, 0, 1).unsqueeze(0)

        bos_timestamps = torch.zeros((event_timestamp_seconds.shape[0], 1), device=device, dtype=event_timestamp_seconds.dtype)
        timestamp_seconds = torch.cat([bos_timestamps, event_timestamp_seconds], dim=1)[:, : int(sequence_length)]
        deltas = (timestamp_seconds.unsqueeze(1) - timestamp_seconds.unsqueeze(2)).abs()
        valid_pairs = (timestamp_seconds.unsqueeze(1) > 0) & (timestamp_seconds.unsqueeze(2) > 0)
        time_gap_ids = torch.where(deltas > 0, torch.floor(torch.log2(deltas.to(dtype=torch.float32))).to(dtype=torch.long) + 1, torch.zeros_like(deltas))
        time_gap_ids = time_gap_ids.masked_fill(~valid_pairs, 0).clamp(min=0, max=self.time_gap_bucket_count)
        time_bias = self.time_gap_bias(time_gap_ids).permute(0, 3, 1, 2)
        return bias + time_bias


class GSTTransductionBlock(torch.nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        dropout: float,
        max_position_bucket: int,
        time_gap_bucket_count: int,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by num_heads={num_heads}.")
        self.head_dim = self.hidden_size // self.num_heads
        self.input_norm = RMSNorm(self.hidden_size)
        self.uvqk_projection = torch.nn.Linear(self.hidden_size, self.hidden_size * 4)
        self.rotary_embedding = RotaryPositionEmbedding(self.head_dim, int(max_position_bucket) + 1)
        self.relative_bias = GSTRelativeAttentionBias(
            num_heads=self.num_heads,
            max_position_bucket=int(max_position_bucket),
            time_gap_bucket_count=int(time_gap_bucket_count),
        )
        self.output_norm = RMSNorm(self.hidden_size)
        self.output_projection = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.dropout = torch.nn.Dropout(float(dropout))

    def _split_heads(self, values: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = values.shape
        return values.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        key_padding_mask: torch.Tensor,
        event_time_gap_ids: torch.Tensor,
        event_timestamp_seconds: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        normalized = self.input_norm(hidden_states)
        u, v, q, k = self.uvqk_projection(normalized).chunk(4, dim=-1)
        u_heads = self._split_heads(u)
        v_heads = self._split_heads(v)
        q_heads = self.rotary_embedding(self._split_heads(q))
        k_heads = self.rotary_embedding(self._split_heads(k))

        logits = torch.matmul(q_heads, k_heads.transpose(-2, -1)) * (self.head_dim ** -0.5)
        logits = logits + self.relative_bias(
            sequence_length=int(hidden_states.shape[1]),
            event_timestamp_seconds=event_timestamp_seconds,
        ).to(dtype=logits.dtype)
        invalid_mask = attention_mask.unsqueeze(0).unsqueeze(0) | key_padding_mask.unsqueeze(1).unsqueeze(2)
        logits = logits.masked_fill(invalid_mask, 0.0).clamp(min=-20.0, max=20.0)
        weights = F.silu(logits).masked_fill(invalid_mask, 0.0)
        valid_key_count = (~invalid_mask).sum(dim=-1, keepdim=True).clamp(min=1).to(dtype=weights.dtype)
        weights = weights / valid_key_count
        weights = self.dropout(weights)

        mixed = torch.matmul(weights, v_heads)
        mixed = mixed * torch.sigmoid(u_heads)
        mixed = mixed.transpose(1, 2).contiguous().view(hidden_states.shape[0], hidden_states.shape[1], self.hidden_size)
        mixed = self.output_projection(self.output_norm(mixed))
        return residual + self.dropout(mixed)


class GenerativeSequentialTransducer(torch.nn.Module):
    def __init__(
        self,
        *,
        sid_vocab_sizes: list[int] | tuple[int, ...],
        item_embedding_dim: int,
        item_tower: TrainableItemTower | None = None,
        action_vocab_size: int = 8,
        max_seq_len: int = 256,
        hidden_size: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        time_gap_bucket_count: int = 64,
        timestamp_bucket_count: int = 8192,
        timestamp_fourier_bands: int = 16,
        similarity_function: str = "cosine",
        user_hash_size: int = 200_003,
        user_feature_hash_size: int = 50_003,
        user_sparse_feature_count: int = 0,
        user_array_feature_count: int = 0,
        user_array_max_len: int = 5,
        gradient_checkpointing: bool = False,
        use_item_embedding_film: bool = False,
    ) -> None:
        super().__init__()
        self.sid_vocab_sizes = tuple(int(size) for size in sid_vocab_sizes)
        self.sid_class_sizes = tuple(max(1, int(size) - 1) for size in self.sid_vocab_sizes)
        self.num_sid_levels = len(self.sid_class_sizes)
        self.hidden_size = int(hidden_size)
        self.max_seq_len = int(max_seq_len)
        self.item_embedding_dim = int(item_embedding_dim)
        self.item_tower = item_tower
        self.action_vocab_size = max(1, int(action_vocab_size))
        self.time_gap_bucket_count = max(2, int(time_gap_bucket_count))
        self.timestamp_bucket_count = max(2, int(timestamp_bucket_count))
        self.similarity_function = str(similarity_function).strip().lower()
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.use_item_embedding_film = bool(use_item_embedding_film)

        self.user_hash_size = max(2, int(user_hash_size))
        self.user_feature_hash_size = max(2, int(user_feature_hash_size))
        self.user_sparse_feature_count = max(0, int(user_sparse_feature_count))
        self.user_array_feature_count = max(0, int(user_array_feature_count))
        self.user_array_max_len = max(1, int(user_array_max_len))

        self.item_projection = torch.nn.Sequential(
            torch.nn.LayerNorm(self.item_embedding_dim),
            torch.nn.Linear(self.item_embedding_dim, self.hidden_size),
        )
        self.sequence_film_projection = torch.nn.Linear(self.hidden_size, self.hidden_size * 2) if self.use_item_embedding_film else None
        self.action_embedding = torch.nn.Embedding(self.action_vocab_size + 1, self.hidden_size, padding_idx=0)
        self.time_gap_embedding = torch.nn.Embedding(self.time_gap_bucket_count + 1, self.hidden_size, padding_idx=0)
        self.hour_embedding = torch.nn.Embedding(25, self.hidden_size, padding_idx=0)
        self.weekday_embedding = torch.nn.Embedding(8, self.hidden_size, padding_idx=0)
        self.token_type_embedding = torch.nn.Embedding(2, self.hidden_size)
        self.pos_embedding = torch.nn.Embedding(self.max_seq_len + 1, self.hidden_size)
        self.dropout = torch.nn.Dropout(float(dropout))
        self.query_projection = torch.nn.Sequential(
            torch.nn.LayerNorm(self.hidden_size),
            torch.nn.Linear(self.hidden_size, self.item_embedding_dim),
        )

        self.user_id_embedding = torch.nn.Embedding(self.user_hash_size, self.hidden_size, padding_idx=0)
        self.user_sparse_embeddings = torch.nn.ModuleList(
            [
                torch.nn.Embedding(self.user_feature_hash_size, self.hidden_size, padding_idx=0)
                for _ in range(self.user_sparse_feature_count)
            ]
        )
        self.user_array_embeddings = torch.nn.ModuleList(
            [
                torch.nn.Embedding(self.user_feature_hash_size, self.hidden_size, padding_idx=0)
                for _ in range(self.user_array_feature_count)
            ]
        )

        self.decoder_layers = torch.nn.ModuleList(
            [
                GSTTransductionBlock(
                    hidden_size=self.hidden_size,
                    num_heads=int(num_heads),
                    dropout=float(dropout),
                    max_position_bucket=self.max_seq_len,
                    time_gap_bucket_count=self.time_gap_bucket_count,
                )
                for _ in range(int(num_layers))
            ]
        )
        if self.decoder_layers:
            self.backbone_output_norms = torch.nn.ModuleList(
                RMSNorm(self.hidden_size) for _ in range(int(num_layers))
            )
        else:
            self.backbone_output_norms = torch.nn.ModuleList()
        self.final_norm = RMSNorm(self.hidden_size)
        self.hierarchical_sid_head = HierarchicalSidAttentionHead(
            sid_class_sizes=self.sid_class_sizes,
            hidden_size=self.hidden_size,
            num_heads=int(num_heads),
            dropout=float(dropout),
            num_backbone_layers=max(1, int(num_layers)),
        )

    @staticmethod
    def _causal_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones((length, length), device=device, dtype=torch.bool), diagonal=1)

    @staticmethod
    def _sequence_with_non_sequence_mask(
        *,
        sequence_length: int,
        non_sequence_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        total_length = int(sequence_length) + int(non_sequence_length)
        return torch.triu(torch.ones((total_length, total_length), device=device, dtype=torch.bool), diagonal=1)

    def _hash_ids(self, values: torch.Tensor, bucket_size: int) -> torch.Tensor:
        return _hash_positive_ids(values, int(bucket_size))

    def _build_user_token_embedding(
        self,
        *,
        user_id: torch.Tensor,
        user_sparse: torch.Tensor | None = None,
        user_array: torch.Tensor | None = None,
        user_array_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _build_user_token_embedding_from_tables(
            user_id_embedding=self.user_id_embedding,
            user_sparse_embeddings=self.user_sparse_embeddings,
            user_array_embeddings=self.user_array_embeddings,
            user_hash_size=self.user_hash_size,
            user_feature_hash_size=self.user_feature_hash_size,
            user_id=user_id,
            user_sparse=user_sparse,
            user_array=user_array,
            user_array_mask=user_array_mask,
        )

    def _build_event_embeddings(
        self,
        *,
        event_item_embeddings: torch.Tensor,
        event_action_ids: torch.Tensor,
        event_time_gap_ids: torch.Tensor,
        event_timestamp_ids: torch.Tensor,
        event_weekday_ids: torch.Tensor,
        event_timestamp_seconds: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        event_mask: torch.Tensor,
        user_id: torch.Tensor,
        user_sparse: torch.Tensor | None = None,
        user_array: torch.Tensor | None = None,
        user_array_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = event_item_embeddings.shape
        positions = torch.arange(1, seq_len + 1, device=event_item_embeddings.device).unsqueeze(0).expand(batch_size, -1)
        user_token = self._build_user_token_embedding(
            user_id=user_id,
            user_sparse=user_sparse,
            user_array=user_array,
            user_array_mask=user_array_mask,
        )
        item_hidden = self.item_projection(event_item_embeddings)
        interaction_hidden = (
            self.action_embedding(event_action_ids.clamp(min=0, max=self.action_vocab_size))
            + self.time_gap_embedding(event_time_gap_ids.clamp(min=0, max=self.time_gap_bucket_count))
            + self.hour_embedding(event_timestamp_ids.clamp(min=0, max=24))
            + self.weekday_embedding(event_weekday_ids.clamp(min=0, max=7))
        )
        sequence_hidden = item_hidden + interaction_hidden
        if self.sequence_film_projection is not None:
            film_gamma, film_beta = self.sequence_film_projection(user_token).chunk(2, dim=-1)
            sequence_hidden = sequence_hidden * (1.0 + film_gamma.unsqueeze(1)) + film_beta.unsqueeze(1)
        event_hidden = (
            self.pos_embedding(positions)
            + self.token_type_embedding(torch.zeros_like(event_action_ids, dtype=torch.long))
            + sequence_hidden
        )
        user_position = torch.zeros((batch_size, 1), device=event_item_embeddings.device, dtype=torch.long)
        user_hidden = (
            user_token.unsqueeze(1)
            + self.pos_embedding(user_position)
            + self.token_type_embedding(torch.ones((batch_size, 1), device=event_item_embeddings.device, dtype=torch.long))
        )
        hidden = torch.cat([user_hidden, event_hidden], dim=1)
        bos_mask = torch.ones((batch_size, 1), device=event_mask.device, dtype=torch.bool)
        extended_mask = torch.cat([bos_mask, event_mask], dim=1)
        hidden = self.dropout(hidden)
        return hidden * extended_mask.unsqueeze(-1).to(hidden.dtype), extended_mask

    def encode_events(
        self,
        *,
        event_item_embeddings: torch.Tensor,
        event_action_ids: torch.Tensor,
        event_time_gap_ids: torch.Tensor,
        event_timestamp_ids: torch.Tensor,
        event_weekday_ids: torch.Tensor,
        event_timestamp_seconds: torch.Tensor,
        token_type_ids: torch.Tensor,
        event_mask: torch.Tensor,
        user_id: torch.Tensor,
        user_sparse: torch.Tensor | None = None,
        user_array: torch.Tensor | None = None,
        user_array_mask: torch.Tensor | None = None,
    ) -> EncodedStates:
        event_seq_len = int(event_item_embeddings.shape[1])
        hidden, extended_event_mask = self._build_event_embeddings(
            event_item_embeddings=event_item_embeddings,
            event_action_ids=event_action_ids,
            event_time_gap_ids=event_time_gap_ids,
            event_timestamp_ids=event_timestamp_ids,
            event_weekday_ids=event_weekday_ids,
            event_timestamp_seconds=event_timestamp_seconds,
            token_type_ids=token_type_ids,
            event_mask=event_mask,
            user_id=user_id,
            user_sparse=user_sparse,
            user_array=user_array,
            user_array_mask=user_array_mask,
        )
        causal_mask = self._sequence_with_non_sequence_mask(
            sequence_length=event_seq_len,
            non_sequence_length=1,
            device=event_item_embeddings.device,
        )
        layer_hidden_states: list[torch.Tensor] = []
        non_sequence_layer_hidden_states: list[torch.Tensor] = []
        encoded = hidden
        for layer_idx, decoder_layer in enumerate(self.decoder_layers):
            if self.gradient_checkpointing and self.training:
                def run_layer(layer_input: torch.Tensor, layer: torch.nn.Module = decoder_layer) -> torch.Tensor:
                    return layer(
                        layer_input,
                        attention_mask=causal_mask,
                        key_padding_mask=~extended_event_mask,
                        event_time_gap_ids=event_time_gap_ids,
                        event_timestamp_seconds=event_timestamp_seconds,
                    )

                encoded = checkpoint(run_layer, encoded, use_reentrant=False)
            else:
                encoded = decoder_layer(
                    encoded,
                    attention_mask=causal_mask,
                    key_padding_mask=~extended_event_mask,
                    event_time_gap_ids=event_time_gap_ids,
                    event_timestamp_seconds=event_timestamp_seconds,
                )
            layer_output = self.backbone_output_norms[layer_idx](encoded)
            layer_hidden_states.append(layer_output[:, 1:, :])
            non_sequence_layer_hidden_states.append(layer_output[:, :1, :])
        full_final_hidden_states = self.final_norm(encoded)
        final_hidden_states = full_final_hidden_states[:, 1:, :]
        non_sequence_hidden_states = full_final_hidden_states[:, :1, :]
        query_embeddings = self._normalize_queries(final_hidden_states)
        non_sequence_query_embeddings = self._normalize_queries(non_sequence_hidden_states)
        return EncodedStates(
            hidden_states=final_hidden_states,
            layer_hidden_states=tuple(layer_hidden_states),
            query_embeddings=query_embeddings,
            non_sequence_hidden_states=non_sequence_hidden_states,
            non_sequence_layer_hidden_states=tuple(non_sequence_layer_hidden_states),
            non_sequence_query_embeddings=non_sequence_query_embeddings,
        )

    def _normalize_queries(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.query_projection(hidden_states)
        if self.similarity_function == "cosine":
            return F.normalize(hidden_states, p=2.0, dim=-1, eps=1e-12)
        return hidden_states

    def embed_item_ids(
        self,
        item_ids: torch.Tensor,
        item_feature_ids: torch.Tensor | None = None,
        item_hotness_ids: torch.Tensor | None = None,
        item_mm81_embeddings: torch.Tensor | None = None,
        item_mm82_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.item_tower is None:
            raise RuntimeError("embed_item_ids requires item_tower to be configured.")
        if item_feature_ids is None:
            raise ValueError("item_feature_ids must be provided when item_tower is configured.")
        return self.item_tower(
            item_ids=item_ids,
            item_feature_ids=item_feature_ids,
            item_hotness_ids=item_hotness_ids,
            item_mm81_embeddings=item_mm81_embeddings,
            item_mm82_embeddings=item_mm82_embeddings,
        )

    def forward(
        self,
        *,
        event_item_embeddings: torch.Tensor,
        event_action_ids: torch.Tensor,
        event_time_gap_ids: torch.Tensor,
        event_timestamp_ids: torch.Tensor,
        event_weekday_ids: torch.Tensor,
        event_timestamp_seconds: torch.Tensor,
        token_type_ids: torch.Tensor,
        event_mask: torch.Tensor,
        user_id: torch.Tensor,
        target_sid_values: torch.Tensor,
        user_sparse: torch.Tensor | None = None,
        user_array: torch.Tensor | None = None,
        user_array_mask: torch.Tensor | None = None,
    ) -> ModelOutput:
        encoded_states = self.encode_events(
            event_item_embeddings=event_item_embeddings,
            event_action_ids=event_action_ids,
            event_time_gap_ids=event_time_gap_ids,
            event_timestamp_ids=event_timestamp_ids,
            event_weekday_ids=event_weekday_ids,
            event_timestamp_seconds=event_timestamp_seconds,
            token_type_ids=token_type_ids,
            event_mask=event_mask,
            user_id=user_id,
            user_sparse=user_sparse,
            user_array=user_array,
            user_array_mask=user_array_mask,
        )
        sid_logits_by_level = self.hierarchical_sid_head.compute_train_logits(
            final_hidden_states=encoded_states.hidden_states,
            layer_hidden_states=encoded_states.layer_hidden_states,
            event_mask=event_mask,
            target_sid_values=target_sid_values,
        )
        query_embeddings = encoded_states.query_embeddings
        return ModelOutput(
            hidden_states=encoded_states.hidden_states,
            layer_hidden_states=encoded_states.layer_hidden_states,
            query_embeddings=query_embeddings,
            sid_logits_by_level=sid_logits_by_level,
        )

    def level_logits(
        self,
        *,
        query_hidden: torch.Tensor,
        query_base_hidden: torch.Tensor,
        memory_hidden_states: tuple[torch.Tensor, ...],
        memory_mask: torch.Tensor,
        level: int,
        sid_prefix_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.hierarchical_sid_head.predict_level_logits(
            query_hidden=query_hidden,
            query_base_hidden=query_base_hidden,
            memory_hidden_states=memory_hidden_states,
            memory_mask=memory_mask,
            level=int(level),
            sid_prefix_values=sid_prefix_values,
        )

    @staticmethod
    def _gather_last_valid(hidden_states: torch.Tensor, event_mask: torch.Tensor) -> torch.Tensor:
        valid_lengths = event_mask.sum(dim=1).clamp(min=1)
        last_indices = valid_lengths - 1
        batch_indices = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        return hidden_states[batch_indices, last_indices]

    def gather_last_valid_hidden(self, hidden_states: torch.Tensor, event_mask: torch.Tensor) -> torch.Tensor:
        return self._gather_last_valid(hidden_states, event_mask)

    def gather_last_valid_base_hidden(
        self,
        layer_hidden_states: tuple[torch.Tensor, ...],
        event_mask: torch.Tensor,
    ) -> torch.Tensor:
        base_hidden_states = layer_hidden_states[0] if layer_hidden_states else None
        if base_hidden_states is None:
            raise ValueError("layer_hidden_states must contain at least one layer for base hidden gathering.")
        return self._gather_last_valid(base_hidden_states, event_mask)

    def gather_last_valid_query(self, query_embeddings: torch.Tensor, event_mask: torch.Tensor) -> torch.Tensor:
        return self._gather_last_valid(query_embeddings, event_mask)
