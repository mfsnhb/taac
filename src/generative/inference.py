from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from src.generative.decoder import SidDecoder
from src.generative.item_tower import ItemFeatureLookup, embed_item_ids_with_tower


def _pad_token_sequences(
    token_sequences: list[list[int]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not token_sequences:
        raise ValueError("token_sequences must not be empty.")
    max_len = max(len(tokens) for tokens in token_sequences)
    batch_size = len(token_sequences)
    tokens = torch.full((batch_size, max_len), int(pad_token_id), dtype=torch.long, device=device)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    for row_idx, sequence in enumerate(token_sequences):
        length = len(sequence)
        if length <= 0:
            continue
        tokens[row_idx, :length] = torch.tensor(sequence, dtype=torch.long, device=device)
        mask[row_idx, :length] = True
    return tokens, mask


def _sid_tuple_from_tokens(model: torch.nn.Module, sid_tokens: list[int]) -> tuple[int, ...]:
    return tuple(model.token_layout.sid_from_token(level, int(token_id)) for level, token_id in enumerate(sid_tokens))


def _allowed_token_ids_for_prefix(
    *,
    model: torch.nn.Module,
    decoder: SidDecoder,
    sid_level: int,
    sid_tokens: list[int],
) -> list[int]:
    sid_prefix = _sid_tuple_from_tokens(model=model, sid_tokens=sid_tokens)
    allowed_sid_values = decoder.allowed_next_sid_values(sid_prefix)
    if not allowed_sid_values:
        sid_start, sid_end = model.token_layout.sid_token_range(sid_level)
        return list(range(int(sid_start), int(sid_end)))
    return [int(model.token_layout.sid_token(sid_level, sid_value)) for sid_value in allowed_sid_values]


def _apply_prefix_constraint(
    *,
    model: torch.nn.Module,
    decoder: SidDecoder,
    sid_level: int,
    sid_token_prefixes: list[list[int]],
    level_logits: torch.Tensor,
) -> torch.Tensor:
    masked_logits = torch.full_like(level_logits, float("-inf"))
    sid_start, _ = model.token_layout.sid_token_range(sid_level)
    level_width = int(level_logits.shape[-1])
    for row_idx, sid_tokens in enumerate(sid_token_prefixes):
        allowed_global_ids = _allowed_token_ids_for_prefix(
            model=model,
            decoder=decoder,
            sid_level=sid_level,
            sid_tokens=sid_tokens,
        )
        local_ids = [
            int(token_id) - int(sid_start)
            for token_id in allowed_global_ids
            if int(sid_start) <= int(token_id) < int(sid_start) + level_width
        ]
        if not local_ids:
            masked_logits[row_idx] = level_logits[row_idx]
            continue
        local_index = torch.tensor(local_ids, dtype=torch.long, device=level_logits.device)
        masked_logits[row_idx, local_index] = level_logits[row_idx, local_index]
    return masked_logits


def _decode_with_sid_beam(
    *,
    decoder: SidDecoder,
    sid_tuple_beam: list[tuple[int, ...]],
    top_k: int,
    decode_cache: dict[tuple[tuple[int, ...], bool, bool], list[int]] | None = None,
) -> list[int]:
    merged: list[int] = []
    seen: set[int] = set()

    def append_items(items: list[int]) -> bool:
        for item_id in items:
            if item_id in seen:
                continue
            seen.add(item_id)
            merged.append(item_id)
            if len(merged) >= top_k:
                return True
        return False

    def decode_cached(sid_tuple: tuple[int, ...], *, include_fallback: bool, use_prefix: bool) -> list[int]:
        cache_key = (sid_tuple, bool(include_fallback), bool(use_prefix))
        if decode_cache is not None and cache_key in decode_cache:
            return decode_cache[cache_key]
        items = decoder.decode(
            sid_values=sid_tuple,
            top_k=top_k,
            include_fallback=bool(include_fallback),
            use_prefix=bool(use_prefix),
        )
        if decode_cache is not None:
            decode_cache[cache_key] = items
        return items

    for include_fallback, use_prefix in ((False, False), (False, True), (True, True)):
        for sid_tuple in sid_tuple_beam:
            if append_items(decode_cached(sid_tuple, include_fallback=include_fallback, use_prefix=use_prefix)):
                return merged
    return merged


def _decode_scored_items_with_sid_beam(
    *,
    decoder: SidDecoder,
    scored_sid_tuple_beam: list[tuple[tuple[int, ...], float]],
    top_k: int,
    decode_cache: dict[tuple[tuple[int, ...], bool, bool], list[int]] | None = None,
) -> tuple[list[int], list[float]]:
    merged: list[int] = []
    scores: list[float] = []
    seen: set[int] = set()

    def append_items(items: list[int], sid_score: float) -> bool:
        for item_id in items:
            if item_id in seen:
                continue
            seen.add(item_id)
            merged.append(int(item_id))
            scores.append(float(sid_score))
            if len(merged) >= top_k:
                return True
        return False

    def decode_cached(sid_tuple: tuple[int, ...], *, include_fallback: bool, use_prefix: bool) -> list[int]:
        cache_key = (sid_tuple, bool(include_fallback), bool(use_prefix))
        if decode_cache is not None and cache_key in decode_cache:
            return decode_cache[cache_key]
        items = decoder.decode(
            sid_values=sid_tuple,
            top_k=top_k,
            include_fallback=bool(include_fallback),
            use_prefix=bool(use_prefix),
        )
        if decode_cache is not None:
            decode_cache[cache_key] = items
        return items

    for include_fallback, use_prefix in ((False, False), (False, True), (True, True)):
        for sid_tuple, sid_score in scored_sid_tuple_beam:
            items = decode_cached(sid_tuple, include_fallback=include_fallback, use_prefix=use_prefix)
            if append_items(items, sid_score=float(sid_score)):
                return merged, scores
    return merged, scores


def _prepare_encoder_decoder_prefixes(
    model: torch.nn.Module,
    batch_size: int,
    click_action: int,
) -> list[list[int]]:
    click_action_token = int(model.token_layout.action_token(int(click_action)))
    return [[int(model.token_layout.bos_token_id), click_action_token] for _ in range(batch_size)]


def _greedy_sid_tuples_encoder_decoder(
    *,
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    decoder: SidDecoder,
    click_action: int,
) -> list[tuple[int, ...]]:
    batch_size = int(batch["encoder_tokens"].shape[0])
    device = batch["encoder_tokens"].device
    prefixes = _prepare_encoder_decoder_prefixes(model=model, batch_size=batch_size, click_action=int(click_action))
    generated_tokens: list[list[int]] = [[] for _ in range(batch_size)]

    for sid_level in range(int(model.num_sid_levels)):
        input_tokens, input_mask = _pad_token_sequences(
            token_sequences=prefixes,
            pad_token_id=int(model.token_layout.pad_token_id),
            device=device,
        )
        logits = model.predict_next_token(
            encoder_input_tokens=batch["encoder_tokens"],
            encoder_input_mask=batch["encoder_mask"],
            decoder_input_tokens=input_tokens,
            decoder_input_mask=input_mask,
            user_id=batch["user_id"],
            user_sparse=batch.get("user_sparse"),
            user_array=batch.get("user_array"),
            user_array_mask=batch.get("user_array_mask"),
        )
        sid_start, sid_end = model.token_layout.sid_token_range(sid_level)
        level_logits = _apply_prefix_constraint(
            model=model,
            decoder=decoder,
            sid_level=sid_level,
            sid_token_prefixes=generated_tokens,
            level_logits=logits[:, sid_start:sid_end],
        )
        next_local_ids = level_logits.argmax(dim=-1)
        next_global_ids = next_local_ids + sid_start
        next_tokens = [int(token_id) for token_id in next_global_ids.detach().cpu().tolist()]
        for row_idx, token_id in enumerate(next_tokens):
            prefixes[row_idx].append(token_id)
            generated_tokens[row_idx].append(token_id)
    return [_sid_tuple_from_tokens(model=model, sid_tokens=tokens) for tokens in generated_tokens]


def _beam_sid_tuples_encoder_decoder(
    *,
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    decoder: SidDecoder,
    beam_size: int,
    click_action: int,
) -> list[list[tuple[int, ...]]]:
    batch_size = int(batch["encoder_tokens"].shape[0])
    beam_size = max(1, int(beam_size))
    beam_width = min(max(beam_size, beam_size * beam_size), 32)
    device = batch["encoder_tokens"].device

    initial_prefixes = _prepare_encoder_decoder_prefixes(model=model, batch_size=batch_size, click_action=int(click_action))
    beams: list[list[tuple[list[int], list[int], float]]] = [
        [(prefix, [], 0.0)] for prefix in initial_prefixes
    ]

    for sid_level in range(int(model.num_sid_levels)):
        sid_start, sid_end = model.token_layout.sid_token_range(sid_level)
        flat_tokens: list[list[int]] = []
        flat_sid_tokens: list[list[int]] = []
        flat_scores: list[float] = []
        flat_sample_indices: list[int] = []
        for sample_idx, sample_beams in enumerate(beams):
            for token_seq, sid_seq, score in sample_beams:
                flat_tokens.append(token_seq)
                flat_sid_tokens.append(sid_seq)
                flat_scores.append(float(score))
                flat_sample_indices.append(sample_idx)

        if not flat_tokens:
            break

        input_tokens, input_mask = _pad_token_sequences(
            token_sequences=flat_tokens,
            pad_token_id=int(model.token_layout.pad_token_id),
            device=device,
        )
        sample_indices = torch.tensor(flat_sample_indices, dtype=torch.long, device=device)
        logits = model.predict_next_token(
            encoder_input_tokens=batch["encoder_tokens"].index_select(0, sample_indices),
            encoder_input_mask=batch["encoder_mask"].index_select(0, sample_indices),
            decoder_input_tokens=input_tokens,
            decoder_input_mask=input_mask,
            user_id=batch["user_id"].index_select(0, sample_indices),
            user_sparse=batch["user_sparse"].index_select(0, sample_indices),
            user_array=batch["user_array"].index_select(0, sample_indices),
            user_array_mask=batch["user_array_mask"].index_select(0, sample_indices),
        )
        level_logits = _apply_prefix_constraint(
            model=model,
            decoder=decoder,
            sid_level=sid_level,
            sid_token_prefixes=flat_sid_tokens,
            level_logits=logits[:, sid_start:sid_end],
        )
        top_k = min(beam_size, int(level_logits.shape[-1]))
        log_probs = torch.log_softmax(level_logits, dim=-1)
        top_scores, top_local_ids = torch.topk(log_probs, k=top_k, dim=-1)

        top_scores_cpu = top_scores.detach().cpu().tolist()
        top_local_ids_cpu = top_local_ids.detach().cpu().tolist()
        candidates_per_sample: list[list[tuple[list[int], list[int], float]]] = [[] for _ in range(batch_size)]
        for row_idx, sample_idx in enumerate(flat_sample_indices):
            base_seq = flat_tokens[row_idx]
            base_sid = flat_sid_tokens[row_idx]
            base_score = float(flat_scores[row_idx])
            for local_id, logp in zip(top_local_ids_cpu[row_idx], top_scores_cpu[row_idx]):
                if not math.isfinite(float(logp)):
                    continue
                token_id = int(local_id) + sid_start
                candidates_per_sample[sample_idx].append(
                    (
                        [*base_seq, token_id],
                        [*base_sid, token_id],
                        base_score + float(logp),
                    )
                )

        new_beams: list[list[tuple[list[int], list[int], float]]] = []
        for sample_candidates in candidates_per_sample:
            sample_candidates.sort(key=lambda item: item[2], reverse=True)
            new_beams.append(sample_candidates[:beam_width] if sample_candidates else [])
        beams = new_beams

    output: list[list[tuple[int, ...]]] = []
    for sample_beams in beams:
        sid_beam: list[tuple[int, ...]] = []
        for _, sid_tokens, _ in sample_beams:
            if len(sid_tokens) != int(model.num_sid_levels):
                continue
            sid_beam.append(_sid_tuple_from_tokens(model=model, sid_tokens=sid_tokens))
        if not sid_beam:
            sid_beam = [tuple(0 for _ in range(int(model.num_sid_levels)))]
        output.append(sid_beam)
    return output


@torch.no_grad()
def predict_topk_items_encoder_decoder(
    *,
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    decoder: SidDecoder,
    top_k: int = 10,
    beam_size: int = 1,
    click_action: int = 1,
) -> tuple[list[list[int]], list[list[tuple[int, ...]]]]:
    model.eval()
    if int(beam_size) <= 1:
        sid_tuples = _greedy_sid_tuples_encoder_decoder(
            model=model,
            batch=batch,
            decoder=decoder,
            click_action=int(click_action),
        )
        sid_tuple_beams = [[sid_tuple] for sid_tuple in sid_tuples]
        predictions = [decoder.decode(sid_values=sid_tuple, top_k=int(top_k)) for sid_tuple in sid_tuples]
        return predictions, sid_tuple_beams

    sid_tuple_beams = _beam_sid_tuples_encoder_decoder(
        model=model,
        batch=batch,
        decoder=decoder,
        beam_size=int(beam_size),
        click_action=int(click_action),
    )
    decode_cache: dict[tuple[tuple[int, ...], bool, bool], list[int]] = {}
    predictions = [
        _decode_with_sid_beam(
            decoder=decoder,
            sid_tuple_beam=sample_beam,
            top_k=int(top_k),
            decode_cache=decode_cache,
        )
        for sample_beam in sid_tuple_beams
    ]
    return predictions, sid_tuple_beams


def _beam_scored_sid_tuples_gst(
    *,
    model: torch.nn.Module,
    query_hidden: torch.Tensor,
    query_base_hidden: torch.Tensor,
    memory_hidden_states: tuple[torch.Tensor, ...],
    memory_mask: torch.Tensor,
    beam_size: int,
) -> list[list[tuple[tuple[int, ...], float]]]:
    batch_size = int(query_hidden.shape[0])
    beam_size = max(1, int(beam_size))
    beam_width = max(beam_size, beam_size * beam_size)
    beams: list[list[tuple[list[int], float]]] = [[([], 0.0)] for _ in range(batch_size)]

    for level_idx in range(int(model.num_sid_levels)):
        flat_queries: list[torch.Tensor] = []
        flat_prefixes: list[list[int]] = []
        flat_scores: list[float] = []
        flat_sample_indices: list[int] = []
        for sample_idx, sample_beams in enumerate(beams):
            for sid_prefix, score in sample_beams:
                flat_queries.append(query_hidden[sample_idx])
                flat_prefixes.append(list(sid_prefix))
                flat_scores.append(float(score))
                flat_sample_indices.append(sample_idx)
        if not flat_queries:
            break

        query_batch = torch.stack(flat_queries, dim=0)
        flat_sample_index_tensor = torch.tensor(flat_sample_indices, dtype=torch.long, device=query_batch.device)
        query_base_batch = query_base_hidden.index_select(0, flat_sample_index_tensor)
        memory_hidden_batch = tuple(
            layer_hidden.index_select(0, flat_sample_index_tensor) for layer_hidden in memory_hidden_states
        )
        memory_mask_batch = memory_mask.index_select(0, flat_sample_index_tensor)
        sid_prefix_tensor = None
        if level_idx > 0:
            sid_prefix_tensor = torch.tensor(flat_prefixes, dtype=torch.long, device=query_batch.device)
        logits = model.level_logits(
            query_hidden=query_batch,
            query_base_hidden=query_base_batch,
            memory_hidden_states=memory_hidden_batch,
            memory_mask=memory_mask_batch,
            level=level_idx,
            sid_prefix_values=sid_prefix_tensor,
        )
        log_probs = F.log_softmax(logits, dim=-1)
        top_k = min(beam_size, int(log_probs.shape[-1]))
        top_scores, top_indices = torch.topk(log_probs, k=top_k, dim=-1)
        top_scores_cpu = top_scores.detach().cpu().tolist()
        top_indices_cpu = top_indices.detach().cpu().tolist()

        candidates_per_sample: list[list[tuple[list[int], float]]] = [[] for _ in range(batch_size)]
        for row_idx, sample_idx in enumerate(flat_sample_indices):
            base_prefix = flat_prefixes[row_idx]
            base_score = float(flat_scores[row_idx])
            for sid_value, logp in zip(top_indices_cpu[row_idx], top_scores_cpu[row_idx]):
                if not math.isfinite(float(logp)):
                    continue
                candidates_per_sample[sample_idx].append(([*base_prefix, int(sid_value)], base_score + float(logp)))

        new_beams: list[list[tuple[list[int], float]]] = []
        for sample_candidates in candidates_per_sample:
            sample_candidates.sort(key=lambda item: item[1], reverse=True)
            new_beams.append(sample_candidates[:beam_width] if sample_candidates else [])
        beams = new_beams

    output: list[list[tuple[tuple[int, ...], float]]] = []
    for sample_beams in beams:
        sample_output = [
            (tuple(int(value) for value in sid_values), float(score)) for sid_values, score in sample_beams
        ]
        if not sample_output:
            sample_output = [(tuple(0 for _ in range(int(model.num_sid_levels))), 0.0)]
        output.append(sample_output)
    return output


def _beam_sid_tuples_gst(
    *,
    model: torch.nn.Module,
    query_hidden: torch.Tensor,
    query_base_hidden: torch.Tensor,
    memory_hidden_states: tuple[torch.Tensor, ...],
    memory_mask: torch.Tensor,
    beam_size: int,
) -> list[list[tuple[int, ...]]]:
    scored_beams = _beam_scored_sid_tuples_gst(
        model=model,
        query_hidden=query_hidden,
        query_base_hidden=query_base_hidden,
        memory_hidden_states=memory_hidden_states,
        memory_mask=memory_mask,
        beam_size=beam_size,
    )
    return [[sid_tuple for sid_tuple, _ in sample_beam] for sample_beam in scored_beams]


def _rerank_candidate_batches_with_queries(
    *,
    query_embeddings: torch.Tensor,
    candidate_item_id_batches: list[list[int]],
    model: torch.nn.Module,
    item_feature_lookup: ItemFeatureLookup,
    top_k: int,
    candidate_prior_score_batches: list[list[float]] | None = None,
    dense_score_weight: float = 1.0,
) -> list[list[int]]:
    max_candidate_count = max((len(candidate_item_ids) for candidate_item_ids in candidate_item_id_batches), default=0)
    if max_candidate_count <= 0:
        return [[] for _ in candidate_item_id_batches]

    candidate_tensor = torch.zeros(
        (len(candidate_item_id_batches), max_candidate_count),
        dtype=torch.long,
    )
    candidate_mask = torch.zeros_like(candidate_tensor, dtype=torch.bool)
    prior_scores = torch.zeros_like(candidate_tensor, dtype=query_embeddings.dtype)
    for row_idx, candidate_item_ids in enumerate(candidate_item_id_batches):
        if not candidate_item_ids:
            continue
        row_candidates = torch.tensor([int(item_id) for item_id in candidate_item_ids], dtype=torch.long)
        candidate_tensor[row_idx, : int(row_candidates.numel())] = row_candidates
        candidate_mask[row_idx, : int(row_candidates.numel())] = True
        if candidate_prior_score_batches is not None:
            row_scores = candidate_prior_score_batches[row_idx][: int(row_candidates.numel())]
            prior_scores[row_idx, : len(row_scores)] = torch.tensor(row_scores, dtype=query_embeddings.dtype)

    if getattr(model, "item_tower", None) is None:
        raise RuntimeError("GST rerank requires a trainable item_tower.")
    candidate_embeddings = embed_item_ids_with_tower(
        model=model,
        item_feature_lookup=item_feature_lookup,
        item_ids=candidate_tensor.to(device=query_embeddings.device),
        tower="retrieval",
    ).to(dtype=query_embeddings.dtype)
    valid_mask = candidate_mask.to(device=query_embeddings.device) & (candidate_embeddings.abs().sum(dim=-1) > 0)
    candidate_embeddings = F.normalize(candidate_embeddings, p=2.0, dim=-1, eps=1e-12)
    scores = torch.bmm(candidate_embeddings, query_embeddings.unsqueeze(-1)).squeeze(-1)
    if candidate_prior_score_batches is not None:
        prior_scores = prior_scores.to(device=query_embeddings.device)
        scores = prior_scores + float(dense_score_weight) * scores
        rank_tiebreak = torch.arange(max_candidate_count, device=scores.device, dtype=scores.dtype)
        scores = scores - rank_tiebreak.unsqueeze(0) * 1e-6
    scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
    rerank_k = min(int(top_k), int(max_candidate_count))
    top_indices = torch.topk(scores, k=rerank_k, dim=-1).indices.detach().cpu()

    reranked_batches: list[list[int]] = []
    for row_idx, top_row_indices in enumerate(top_indices.tolist()):
        candidate_item_ids = candidate_item_id_batches[row_idx]
        reranked_items: list[int] = []
        for candidate_idx in top_row_indices:
            if int(candidate_idx) >= len(candidate_item_ids):
                continue
            item_id = int(candidate_item_ids[int(candidate_idx)])
            if item_id > 0:
                reranked_items.append(item_id)
            if len(reranked_items) >= int(top_k):
                break
        reranked_batches.append(reranked_items)
    return reranked_batches


def _interacted_item_set(
    *,
    event_item_ids: torch.Tensor,
    event_mask: torch.Tensor,
) -> set[int]:
    valid_item_ids = event_item_ids[event_mask].detach().cpu().tolist()
    return {int(item_id) for item_id in valid_item_ids if int(item_id) > 0}


def _filter_interacted_items(candidate_item_ids: list[int], interacted_items: set[int]) -> list[int]:
    if not interacted_items:
        return candidate_item_ids
    return [int(item_id) for item_id in candidate_item_ids if int(item_id) not in interacted_items]


def _filter_interacted_scored_items(
    candidate_item_ids: list[int],
    candidate_scores: list[float],
    interacted_items: set[int],
) -> tuple[list[int], list[float]]:
    if not interacted_items:
        return candidate_item_ids, candidate_scores
    filtered_items: list[int] = []
    filtered_scores: list[float] = []
    for item_id, score in zip(candidate_item_ids, candidate_scores):
        if int(item_id) in interacted_items:
            continue
        filtered_items.append(int(item_id))
        filtered_scores.append(float(score))
    return filtered_items, filtered_scores


@torch.no_grad()
def predict_topk_items_gst(
    *,
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    decoder: SidDecoder,
    item_feature_lookup: ItemFeatureLookup,
    top_k: int = 10,
    beam_size: int = 1,
    rerank: bool = True,
    rerank_mode: str = "dense",
    hybrid_dense_weight: float = 1.0,
) -> tuple[list[list[int]], list[list[tuple[int, ...]]]]:
    model.eval()
    resolved_rerank_mode = str(rerank_mode).strip().lower()
    if not rerank:
        resolved_rerank_mode = "none"
    if resolved_rerank_mode not in {"none", "dense", "hybrid"}:
        raise ValueError(f"Unsupported gst rerank mode: {rerank_mode!r}.")
    device = batch["event_item_ids"].device
    if getattr(model, "item_tower", None) is None:
        raise RuntimeError("GST inference requires a trainable item_tower.")
    event_item_embeddings = embed_item_ids_with_tower(
        model=model,
        item_feature_lookup=item_feature_lookup,
        item_ids=batch["event_item_ids"],
        tower="retrieval",
    )
    encoded_states = model.encode_events(
        event_item_embeddings=event_item_embeddings,
        event_action_ids=batch["event_action_ids"],
        event_time_gap_ids=batch["event_time_gap_ids"],
        token_type_ids=batch["token_type_ids"],
        event_mask=batch["event_mask"],
        user_id=batch["user_id"],
        user_sparse=batch.get("user_sparse"),
        user_array=batch.get("user_array"),
        user_array_mask=batch.get("user_array_mask"),
    )
    final_hidden = encoded_states.non_sequence_hidden_states[:, -1, :]
    final_base_hidden = encoded_states.non_sequence_layer_hidden_states[0][:, -1, :]
    final_queries = encoded_states.non_sequence_query_embeddings[:, -1, :]
    scored_sid_tuple_beams = _beam_scored_sid_tuples_gst(
        model=model,
        query_hidden=final_hidden,
        query_base_hidden=final_base_hidden,
        memory_hidden_states=encoded_states.layer_hidden_states,
        memory_mask=batch["event_mask"],
        beam_size=max(1, int(beam_size)),
    )
    sid_tuple_beams = [[sid_tuple for sid_tuple, _ in sample_beam] for sample_beam in scored_sid_tuple_beams]

    candidate_budget = max(int(top_k) * 10, 200)
    candidate_item_id_batches: list[list[int]] = []
    candidate_sid_score_batches: list[list[float]] = []
    decode_cache: dict[tuple[tuple[int, ...], bool, bool], list[int]] = {}
    for row_idx, scored_sid_tuple_beam in enumerate(scored_sid_tuple_beams):
        candidate_item_ids, candidate_sid_scores = _decode_scored_items_with_sid_beam(
            decoder=decoder,
            scored_sid_tuple_beam=scored_sid_tuple_beam,
            top_k=candidate_budget,
            decode_cache=decode_cache,
        )
        interacted_items = _interacted_item_set(
            event_item_ids=batch["event_item_ids"][row_idx],
            event_mask=batch["event_mask"][row_idx],
        )
        filtered_items, filtered_scores = _filter_interacted_scored_items(
            candidate_item_ids,
            candidate_sid_scores,
            interacted_items,
        )
        candidate_item_id_batches.append(filtered_items)
        candidate_sid_score_batches.append(filtered_scores)

    if resolved_rerank_mode == "none":
        predictions = [candidate_item_ids[: int(top_k)] for candidate_item_ids in candidate_item_id_batches]
        return predictions, sid_tuple_beams

    reranked_batches = _rerank_candidate_batches_with_queries(
        query_embeddings=final_queries,
        candidate_item_id_batches=candidate_item_id_batches,
        model=model,
        item_feature_lookup=item_feature_lookup,
        top_k=int(top_k),
        candidate_prior_score_batches=candidate_sid_score_batches if resolved_rerank_mode == "hybrid" else None,
        dense_score_weight=float(hybrid_dense_weight),
    )
    predictions: list[list[int]] = []
    for candidate_item_ids, reranked_items in zip(candidate_item_id_batches, reranked_batches):
        if not reranked_items:
            reranked_items = candidate_item_ids[: int(top_k)]
        predictions.append([int(item_id) for item_id in reranked_items[: int(top_k)]])
    return predictions, sid_tuple_beams
