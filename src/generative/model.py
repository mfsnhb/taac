from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.generative.dataset import SidTokenLayout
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


class EncoderDecoderSidModel(torch.nn.Module):
    def __init__(
        self,
        *,
        sid_vocab_sizes: list[int] | tuple[int, ...] | int = 257,
        num_sid_levels: int = 2,
        action_vocab_size: int = 8,
        max_seq_len: int = 256,
        hidden_size: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_hidden_size: int = 512,
        dropout: float = 0.1,
        user_hash_size: int = 200_003,
        user_feature_hash_size: int = 50_003,
        user_sparse_feature_count: int = 0,
        user_array_feature_count: int = 0,
        user_array_max_len: int = 5,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(sid_vocab_sizes, int):
            sid_vocab_sizes = [int(sid_vocab_sizes)] * int(num_sid_levels)
        self.token_layout = SidTokenLayout(
            sid_vocab_sizes=tuple(int(size) for size in sid_vocab_sizes),
            action_vocab_size=int(action_vocab_size),
        )
        self.num_sid_levels = self.token_layout.num_sid_levels
        self.max_seq_len = int(max_seq_len)
        self.hidden_size = int(hidden_size)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.user_hash_size = max(2, int(user_hash_size))
        self.user_feature_hash_size = max(2, int(user_feature_hash_size))
        self.user_sparse_feature_count = max(0, int(user_sparse_feature_count))
        self.user_array_feature_count = max(0, int(user_array_feature_count))
        self.user_array_max_len = max(1, int(user_array_max_len))

        self.token_embedding = torch.nn.Embedding(
            self.token_layout.total_vocab_size,
            self.hidden_size,
            padding_idx=self.token_layout.pad_token_id,
        )
        self.pos_embedding = torch.nn.Embedding(self.max_seq_len + self.num_sid_levels + 8, self.hidden_size)
        self.dropout = torch.nn.Dropout(float(dropout))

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

        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=int(num_heads),
            dim_feedforward=int(ffn_hidden_size),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        decoder_layer = torch.nn.TransformerDecoderLayer(
            d_model=self.hidden_size,
            nhead=int(num_heads),
            dim_feedforward=int(ffn_hidden_size),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=int(num_layers))
        self.decoder = torch.nn.TransformerDecoder(decoder_layer, num_layers=int(num_layers))
        self.final_norm = torch.nn.LayerNorm(self.hidden_size)
        self.output_head = torch.nn.Linear(self.hidden_size, self.token_layout.total_vocab_size)

    @staticmethod
    def _causal_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones((length, length), device=device, dtype=torch.bool), diagonal=1)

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

    def _embed_tokens(
        self,
        *,
        input_tokens: torch.Tensor,
        input_mask: torch.Tensor,
        user_id: torch.Tensor,
        user_sparse: torch.Tensor | None = None,
        user_array: torch.Tensor | None = None,
        user_array_mask: torch.Tensor | None = None,
        inject_user_token: bool,
    ) -> torch.Tensor:
        batch_size, seq_len = input_tokens.shape
        if seq_len <= 0:
            raise ValueError("input_tokens must have sequence length > 0")
        if seq_len > int(self.pos_embedding.num_embeddings):
            raise ValueError(
                f"Input length {seq_len} exceeds positional embedding capacity {self.pos_embedding.num_embeddings}"
            )
        positions = torch.arange(seq_len, device=input_tokens.device).unsqueeze(0).expand(batch_size, -1)
        hidden = self.token_embedding(input_tokens) + self.pos_embedding(positions)
        if inject_user_token:
            hidden[:, 0, :] = hidden[:, 0, :] + self._build_user_token_embedding(
                user_id=user_id,
                user_sparse=user_sparse,
                user_array=user_array,
                user_array_mask=user_array_mask,
            )
        hidden = self.dropout(hidden)
        return hidden * input_mask.unsqueeze(-1).to(hidden.dtype)

    def forward(
        self,
        *,
        encoder_input_tokens: torch.Tensor,
        encoder_input_mask: torch.Tensor,
        decoder_input_tokens: torch.Tensor,
        decoder_input_mask: torch.Tensor,
        user_id: torch.Tensor,
        user_sparse: torch.Tensor | None = None,
        user_array: torch.Tensor | None = None,
        user_array_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        src = self._embed_tokens(
            input_tokens=encoder_input_tokens,
            input_mask=encoder_input_mask,
            user_id=user_id,
            user_sparse=user_sparse,
            user_array=user_array,
            user_array_mask=user_array_mask,
            inject_user_token=True,
        )
        if self.gradient_checkpointing and self.training:
            def encode(src_tensor: torch.Tensor) -> torch.Tensor:
                return self.encoder(
                    src_tensor,
                    src_key_padding_mask=~encoder_input_mask,
                )

            memory = checkpoint(encode, src, use_reentrant=False)
        else:
            memory = self.encoder(
                src,
                src_key_padding_mask=~encoder_input_mask,
            )
        seq_len = int(decoder_input_tokens.shape[1])
        tgt = self._embed_tokens(
            input_tokens=decoder_input_tokens,
            input_mask=decoder_input_mask,
            user_id=user_id,
            user_sparse=user_sparse,
            user_array=user_array,
            user_array_mask=user_array_mask,
            inject_user_token=False,
        )
        if self.gradient_checkpointing and self.training:
            def decode(tgt_tensor: torch.Tensor, memory_tensor: torch.Tensor) -> torch.Tensor:
                return self.decoder(
                    tgt=tgt_tensor,
                    memory=memory_tensor,
                    tgt_mask=self._causal_mask(seq_len, decoder_input_tokens.device),
                    tgt_key_padding_mask=~decoder_input_mask,
                    memory_key_padding_mask=~encoder_input_mask,
                )

            decoded = checkpoint(decode, tgt, memory, use_reentrant=False)
        else:
            decoded = self.decoder(
                tgt=tgt,
                memory=memory,
                tgt_mask=self._causal_mask(seq_len, decoder_input_tokens.device),
                tgt_key_padding_mask=~decoder_input_mask,
                memory_key_padding_mask=~encoder_input_mask,
            )
        decoded = self.final_norm(decoded)
        return self.output_head(decoded)

    def predict_next_token(
        self,
        *,
        encoder_input_tokens: torch.Tensor,
        encoder_input_mask: torch.Tensor,
        decoder_input_tokens: torch.Tensor,
        decoder_input_mask: torch.Tensor,
        user_id: torch.Tensor,
        user_sparse: torch.Tensor | None = None,
        user_array: torch.Tensor | None = None,
        user_array_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.forward(
            encoder_input_tokens=encoder_input_tokens,
            encoder_input_mask=encoder_input_mask,
            decoder_input_tokens=decoder_input_tokens,
            decoder_input_mask=decoder_input_mask,
            user_id=user_id,
            user_sparse=user_sparse,
            user_array=user_array,
            user_array_mask=user_array_mask,
        )
        return logits[:, -1, :]


@dataclass(slots=True)
class GSTEncodedStates:
    hidden_states: torch.Tensor
    layer_hidden_states: tuple[torch.Tensor, ...]
    query_embeddings: torch.Tensor
    non_sequence_hidden_states: torch.Tensor
    non_sequence_layer_hidden_states: tuple[torch.Tensor, ...]
    non_sequence_query_embeddings: torch.Tensor


@dataclass(slots=True)
class GSTOutput:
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
        self.sid_class_sizes = tuple(int(size) for size in sid_class_sizes)
        self.num_sid_levels = len(self.sid_class_sizes)
        self.hidden_size = int(hidden_size)

        self.sid_prefix_embeddings = torch.nn.ModuleList(
            torch.nn.Embedding(int(class_size), int(hidden_size) * 2)
            for class_size in self.sid_class_sizes
        )
        self.sid1_attention = ResidualCrossAttentionBlock(
            hidden_size=int(hidden_size),
            num_heads=int(num_heads),
            dropout=float(dropout),
        )
        self.sid1_output_norm = torch.nn.LayerNorm(int(hidden_size))
        self.sid1_output_projection = torch.nn.Linear(int(hidden_size), int(self.sid_class_sizes[0]))

        self.sid_query_projections = torch.nn.ModuleList(
            torch.nn.Linear(int(hidden_size) * 3, int(hidden_size))
            for _ in range(max(0, self.num_sid_levels - 1))
        )
        self.sid_level_attention_blocks = torch.nn.ModuleList(
            torch.nn.ModuleList(
                ResidualCrossAttentionBlock(
                    hidden_size=int(hidden_size),
                    num_heads=int(num_heads),
                    dropout=float(dropout),
                )
                for _ in range(max(1, int(num_backbone_layers)))
            )
            for _ in range(max(0, self.num_sid_levels - 1))
        )
        self.sid_level_output_norms = torch.nn.ModuleList(
            torch.nn.LayerNorm(int(hidden_size)) for _ in range(max(0, self.num_sid_levels - 1))
        )
        self.sid_level_output_projections = torch.nn.ModuleList(
            torch.nn.Linear(int(hidden_size), int(self.sid_class_sizes[level_idx + 1]))
            for level_idx in range(max(0, self.num_sid_levels - 1))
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
            current_embedding = self.sid_prefix_embeddings[previous_level](sid_values)
            prefix_embedding = (
                current_embedding if prefix_embedding is None else prefix_embedding + current_embedding
            )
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
        key_padding_mask = ~event_mask
        attention_mask = torch.triu(
            torch.ones(
                (final_hidden_states.shape[1], final_hidden_states.shape[1]),
                device=final_hidden_states.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )
        logits: list[torch.Tensor] = []

        sid1_hidden = self.sid1_attention(
            final_hidden_states,
            final_hidden_states,
            key_padding_mask=key_padding_mask,
            attention_mask=attention_mask,
        )
        sid1_hidden = self.sid1_output_norm(sid1_hidden)
        logits.append(self.sid1_output_projection(sid1_hidden))

        if self.num_sid_levels == 1:
            return tuple(logits)

        base_hidden_states = layer_hidden_states[0] if layer_hidden_states else final_hidden_states
        for level in range(1, self.num_sid_levels):
            conditioned_query = self._build_conditioned_query(
                base_hidden_states=base_hidden_states,
                sid_prefix_values=target_sid_values,
                level=int(level),
            )
            for block_idx, attention_block in enumerate(self.sid_level_attention_blocks[int(level) - 1]):
                memory_states = layer_hidden_states[min(block_idx, len(layer_hidden_states) - 1)]
                conditioned_query = attention_block(
                    conditioned_query,
                    memory_states,
                    key_padding_mask=key_padding_mask,
                    attention_mask=attention_mask,
                )
            conditioned_query = self.sid_level_output_norms[int(level) - 1](conditioned_query)
            logits.append(self.sid_level_output_projections[int(level) - 1](conditioned_query))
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
        if query_hidden.dim() == 2:
            query_hidden = query_hidden.unsqueeze(1)
        if query_base_hidden.dim() == 2:
            query_base_hidden = query_base_hidden.unsqueeze(1)
        key_padding_mask = ~memory_mask

        if int(level) == 0:
            sid1_hidden = self.sid1_attention(
                query_hidden,
                memory_hidden_states[-1],
                key_padding_mask=key_padding_mask,
            )
            sid1_hidden = self.sid1_output_norm(sid1_hidden)
            return self.sid1_output_projection(sid1_hidden).squeeze(1)

        if sid_prefix_values is None or sid_prefix_values.shape[-1] < int(level):
            raise ValueError(f"sid_prefix_values must contain at least {level} levels for level={level} prediction.")

        conditioned_query = self._build_conditioned_query(
            base_hidden_states=query_base_hidden,
            sid_prefix_values=sid_prefix_values,
            level=int(level),
        )
        for block_idx, attention_block in enumerate(self.sid_level_attention_blocks[int(level) - 1]):
            memory_states = memory_hidden_states[min(block_idx, len(memory_hidden_states) - 1)]
            conditioned_query = attention_block(
                conditioned_query,
                memory_states,
                key_padding_mask=key_padding_mask,
            )
        conditioned_query = self.sid_level_output_norms[int(level) - 1](conditioned_query)
        return self.sid_level_output_projections[int(level) - 1](conditioned_query).squeeze(1)


class RMSNorm(torch.nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(int(hidden_size)))
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.to(dtype=torch.float32).pow(2).mean(dim=-1, keepdim=True)
        normalized = hidden_states * torch.rsqrt(variance.to(dtype=hidden_states.dtype) + self.eps)
        return normalized * self.weight.to(dtype=hidden_states.dtype)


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
        event_time_gap_ids: torch.Tensor,
        event_sequence_length: int,
    ) -> torch.Tensor:
        device = event_time_gap_ids.device
        positions = torch.arange(int(sequence_length), device=device)
        relative_positions = (positions.unsqueeze(0) - positions.unsqueeze(1)).abs().clamp(max=self.max_position_bucket)
        bias = self.position_bias(relative_positions).permute(2, 0, 1).unsqueeze(0)

        time_gap_ids = event_time_gap_ids.clamp(min=0, max=self.time_gap_bucket_count)
        if int(sequence_length) > int(event_sequence_length):
            pad = torch.zeros(
                (time_gap_ids.shape[0], int(sequence_length) - int(event_sequence_length)),
                device=device,
                dtype=time_gap_ids.dtype,
            )
            time_gap_ids = torch.cat([time_gap_ids, pad], dim=1)
        key_time_gap_ids = time_gap_ids[:, : int(sequence_length)]
        time_bias = self.time_gap_bias(key_time_gap_ids).permute(0, 2, 1).unsqueeze(2)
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
        event_sequence_length: int,
    ) -> torch.Tensor:
        residual = hidden_states
        normalized = self.input_norm(hidden_states)
        u, v, q, k = self.uvqk_projection(normalized).chunk(4, dim=-1)
        u_heads = self._split_heads(u)
        v_heads = self._split_heads(v)
        q_heads = self._split_heads(q)
        k_heads = self._split_heads(k)

        logits = torch.matmul(q_heads, k_heads.transpose(-2, -1)) * (self.head_dim ** -0.5)
        logits = logits + self.relative_bias(
            sequence_length=int(hidden_states.shape[1]),
            event_time_gap_ids=event_time_gap_ids,
            event_sequence_length=int(event_sequence_length),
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
        ffn_hidden_size: int = 512,
        dropout: float = 0.1,
        time_gap_bucket_count: int = 64,
        similarity_function: str = "cosine",
        user_hash_size: int = 200_003,
        user_feature_hash_size: int = 50_003,
        user_sparse_feature_count: int = 0,
        user_array_feature_count: int = 0,
        user_array_max_len: int = 5,
        gradient_checkpointing: bool = False,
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
        self.similarity_function = str(similarity_function).strip().lower()
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.user_hash_size = max(2, int(user_hash_size))
        self.user_feature_hash_size = max(2, int(user_feature_hash_size))
        self.user_sparse_feature_count = max(0, int(user_sparse_feature_count))
        self.user_array_feature_count = max(0, int(user_array_feature_count))
        self.user_array_max_len = max(1, int(user_array_max_len))

        self.item_projection = torch.nn.Sequential(
            torch.nn.LayerNorm(self.item_embedding_dim),
            torch.nn.Linear(self.item_embedding_dim, self.hidden_size),
        )
        self.action_embedding = torch.nn.Embedding(self.action_vocab_size + 1, self.hidden_size, padding_idx=0)
        self.time_gap_embedding = torch.nn.Embedding(self.time_gap_bucket_count + 1, self.hidden_size, padding_idx=0)
        self.token_type_embedding = torch.nn.Embedding(2, self.hidden_size)
        self.pos_embedding = torch.nn.Embedding(self.max_seq_len, self.hidden_size)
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
        mask = torch.zeros((total_length, total_length), device=device, dtype=torch.bool)
        sequence_future_mask = torch.triu(
            torch.ones((int(sequence_length), int(sequence_length)), device=device, dtype=torch.bool),
            diagonal=1,
        )
        mask[: int(sequence_length), : int(sequence_length)] = sequence_future_mask
        return mask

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
        token_type_ids: torch.Tensor | None = None,
        event_mask: torch.Tensor,
        user_id: torch.Tensor,
        user_sparse: torch.Tensor | None = None,
        user_array: torch.Tensor | None = None,
        user_array_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = event_item_embeddings.shape
        positions = torch.arange(seq_len, device=event_item_embeddings.device).unsqueeze(0).expand(batch_size, -1)
        event_hidden = (
            self.pos_embedding(positions)
            + self.token_type_embedding(torch.zeros_like(event_action_ids, dtype=torch.long))
            + self.item_projection(event_item_embeddings)
            + self.action_embedding(event_action_ids.clamp(min=0, max=self.action_vocab_size))
            + self.time_gap_embedding(event_time_gap_ids.clamp(min=0, max=self.time_gap_bucket_count))
        )
        user_token = self._build_user_token_embedding(
            user_id=user_id,
            user_sparse=user_sparse,
            user_array=user_array,
            user_array_mask=user_array_mask,
        )
        user_position = torch.full((batch_size, 1), int(seq_len), device=event_item_embeddings.device, dtype=torch.long)
        user_hidden = (
            user_token.unsqueeze(1)
            + self.pos_embedding(user_position)
            + self.token_type_embedding(torch.ones((batch_size, 1), device=event_item_embeddings.device, dtype=torch.long))
        )
        hidden = torch.cat([event_hidden, user_hidden], dim=1)
        non_sequence_mask = torch.ones((batch_size, 1), device=event_mask.device, dtype=torch.bool)
        extended_mask = torch.cat([event_mask, non_sequence_mask], dim=1)
        hidden = self.dropout(hidden)
        return hidden * extended_mask.unsqueeze(-1).to(hidden.dtype), extended_mask

    def encode_events(
        self,
        *,
        event_item_embeddings: torch.Tensor,
        event_action_ids: torch.Tensor,
        event_time_gap_ids: torch.Tensor,
        token_type_ids: torch.Tensor,
        event_mask: torch.Tensor,
        user_id: torch.Tensor,
        user_sparse: torch.Tensor | None = None,
        user_array: torch.Tensor | None = None,
        user_array_mask: torch.Tensor | None = None,
    ) -> GSTEncodedStates:
        event_seq_len = int(event_item_embeddings.shape[1])
        hidden, extended_event_mask = self._build_event_embeddings(
            event_item_embeddings=event_item_embeddings,
            event_action_ids=event_action_ids,
            event_time_gap_ids=event_time_gap_ids,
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
                        event_sequence_length=event_seq_len,
                    )

                encoded = checkpoint(run_layer, encoded, use_reentrant=False)
            else:
                encoded = decoder_layer(
                    encoded,
                    attention_mask=causal_mask,
                    key_padding_mask=~extended_event_mask,
                    event_time_gap_ids=event_time_gap_ids,
                    event_sequence_length=event_seq_len,
                )
            layer_output = self.backbone_output_norms[layer_idx](encoded)
            layer_hidden_states.append(layer_output[:, :event_seq_len, :])
            non_sequence_layer_hidden_states.append(layer_output[:, event_seq_len:, :])
        full_final_hidden_states = self.final_norm(encoded)
        final_hidden_states = full_final_hidden_states[:, :event_seq_len, :]
        non_sequence_hidden_states = full_final_hidden_states[:, event_seq_len:, :]
        query_embeddings = self._normalize_queries(final_hidden_states)
        non_sequence_query_embeddings = self._normalize_queries(non_sequence_hidden_states)
        return GSTEncodedStates(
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
        item_mm81_embeddings: torch.Tensor | None = None,
        item_mm82_embeddings: torch.Tensor | None = None,
        tower: str = "retrieval",
    ) -> torch.Tensor:
        if self.item_tower is None:
            raise RuntimeError("embed_item_ids requires item_tower to be configured.")
        if item_feature_ids is None:
            raise ValueError("item_feature_ids must be provided when item_tower is configured.")
        return self.item_tower(
            item_ids=item_ids,
            item_feature_ids=item_feature_ids,
            item_mm81_embeddings=item_mm81_embeddings,
            item_mm82_embeddings=item_mm82_embeddings,
            tower=tower,
        )

    def forward(
        self,
        *,
        event_item_embeddings: torch.Tensor,
        event_action_ids: torch.Tensor,
        event_time_gap_ids: torch.Tensor,
        token_type_ids: torch.Tensor,
        event_mask: torch.Tensor,
        user_id: torch.Tensor,
        target_sid_values: torch.Tensor,
        user_sparse: torch.Tensor | None = None,
        user_array: torch.Tensor | None = None,
        user_array_mask: torch.Tensor | None = None,
    ) -> GSTOutput:
        encoded_states = self.encode_events(
            event_item_embeddings=event_item_embeddings,
            event_action_ids=event_action_ids,
            event_time_gap_ids=event_time_gap_ids,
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
        return GSTOutput(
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
