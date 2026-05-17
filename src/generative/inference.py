from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from src.generative.decoder import SidDecoder
from src.generative.item_tower import ItemFeatureLookup, embed_item_ids_with_tower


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


def _beam_scored_sid_tuples(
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


def _beam_sid_tuples(
    *,
    model: torch.nn.Module,
    query_hidden: torch.Tensor,
    query_base_hidden: torch.Tensor,
    memory_hidden_states: tuple[torch.Tensor, ...],
    memory_mask: torch.Tensor,
    beam_size: int,
) -> list[list[tuple[int, ...]]]:
    scored_beams = _beam_scored_sid_tuples(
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
    return_scores: bool = False,
) -> list[list[int]] | tuple[list[list[int]], list[list[float]], list[list[float]]]:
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
    ).to(dtype=query_embeddings.dtype)
    valid_mask = candidate_mask.to(device=query_embeddings.device) & (candidate_embeddings.abs().sum(dim=-1) > 0)
    candidate_embeddings = F.normalize(candidate_embeddings, p=2.0, dim=-1, eps=1e-12)
    dense_scores = torch.bmm(candidate_embeddings, query_embeddings.unsqueeze(-1)).squeeze(-1)
    scores = dense_scores
    if candidate_prior_score_batches is not None:
        prior_scores = prior_scores.to(device=query_embeddings.device)
        valid_counts = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1)
        dense_mean = (dense_scores * valid_mask).sum(dim=-1, keepdim=True) / valid_counts
        prior_mean = (prior_scores * valid_mask).sum(dim=-1, keepdim=True) / valid_counts
        dense_centered = (dense_scores - dense_mean).masked_fill(~valid_mask, 0.0)
        prior_centered = (prior_scores - prior_mean).masked_fill(~valid_mask, 0.0)
        dense_std = torch.sqrt((dense_centered.square().sum(dim=-1, keepdim=True) / valid_counts).clamp(min=1e-12))
        prior_std = torch.sqrt((prior_centered.square().sum(dim=-1, keepdim=True) / valid_counts).clamp(min=1e-12))
        scores = prior_centered / prior_std + float(dense_score_weight) * (dense_centered / dense_std)
        rank_tiebreak = torch.arange(max_candidate_count, device=scores.device, dtype=scores.dtype)
        scores = scores - rank_tiebreak.unsqueeze(0) * 1e-6
    scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
    rerank_k = min(int(top_k), int(max_candidate_count))
    top_indices = torch.topk(scores, k=rerank_k, dim=-1).indices.detach().cpu()
    prior_scores_cpu = prior_scores.detach().cpu() if return_scores else None
    dense_scores_cpu = dense_scores.detach().cpu() if return_scores else None

    reranked_batches: list[list[int]] = []
    prior_score_batches: list[list[float]] = []
    dense_score_batches: list[list[float]] = []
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
        if return_scores:
            row_count = len(candidate_item_ids)
            prior_score_batches.append([float(value) for value in prior_scores_cpu[row_idx, :row_count].tolist()])
            dense_score_batches.append([float(value) for value in dense_scores_cpu[row_idx, :row_count].tolist()])
    if return_scores:
        return reranked_batches, prior_score_batches, dense_score_batches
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


def _decode_scored_items_with_sid_beam(
    *,
    decoder: SidDecoder,
    scored_sid_tuple_beam: list[tuple[tuple[int, ...], float]],
    top_k: int,
    include_fallback: bool = True,
    use_prefix: bool = True,
    decode_cache: dict[tuple[tuple[int, ...], bool, bool], list[int]] | None = None,
) -> tuple[list[int], list[float]]:
    candidate_items, candidate_scores, _ = _decode_candidate_and_beam_items(
        decoder=decoder,
        scored_sid_tuple_beam=scored_sid_tuple_beam,
        candidate_top_k=top_k,
        beam_top_k=0,
        include_fallback=include_fallback,
        use_prefix=use_prefix,
        decode_cache=decode_cache,
    )
    return candidate_items, candidate_scores


def _decode_candidate_and_beam_items(
    *,
    decoder: SidDecoder,
    scored_sid_tuple_beam: list[tuple[tuple[int, ...], float]],
    candidate_top_k: int,
    beam_top_k: int,
    include_fallback: bool = True,
    use_prefix: bool = True,
    decode_cache: dict[tuple[tuple[int, ...], bool, bool], list[int]] | None = None,
) -> tuple[list[int], list[float], list[int]]:
    candidate_items: list[int] = []
    candidate_scores: list[float] = []
    beam_items: list[int] = []
    seen_candidates: set[int] = set()
    seen_beam_items: set[int] = set()

    def decode_cached(sid_tuple: tuple[int, ...], *, include_fallback: bool, use_prefix: bool, top_k: int) -> list[int]:
        cache_key = (sid_tuple, bool(include_fallback), bool(use_prefix))
        if decode_cache is not None and cache_key in decode_cache:
            return decode_cache[cache_key][: int(top_k)]
        items = decoder.decode(
            sid_values=sid_tuple,
            top_k=int(top_k),
            include_fallback=bool(include_fallback),
            use_prefix=bool(use_prefix),
        )
        if decode_cache is not None:
            decode_cache[cache_key] = items
        return items

    for sid_tuple, score in scored_sid_tuple_beam:
        exact_items = decode_cached(sid_tuple, include_fallback=False, use_prefix=False, top_k=max(candidate_top_k, beam_top_k))
        for item_id in exact_items:
            item_id = int(item_id)
            if beam_top_k > 0 and item_id not in seen_beam_items:
                seen_beam_items.add(item_id)
                beam_items.append(item_id)
            if len(candidate_items) < int(candidate_top_k) and item_id not in seen_candidates:
                seen_candidates.add(item_id)
                candidate_items.append(item_id)
                candidate_scores.append(float(score))
        if len(candidate_items) >= int(candidate_top_k) and (beam_top_k <= 0 or len(beam_items) >= int(beam_top_k)):
            return candidate_items, candidate_scores, beam_items

    if len(candidate_items) >= int(candidate_top_k):
        return candidate_items, candidate_scores, beam_items

    decode_modes: tuple[tuple[bool, bool], ...] = ()
    if use_prefix:
        decode_modes += ((False, True),)
    if include_fallback:
        decode_modes += ((True, True),)
    for mode_include_fallback, mode_use_prefix in decode_modes:
        for sid_tuple, score in scored_sid_tuple_beam:
            items = decode_cached(
                sid_tuple,
                include_fallback=mode_include_fallback,
                use_prefix=mode_use_prefix,
                top_k=int(candidate_top_k),
            )
            for item_id in items:
                item_id = int(item_id)
                if item_id in seen_candidates:
                    continue
                seen_candidates.add(item_id)
                candidate_items.append(item_id)
                candidate_scores.append(float(score))
                if len(candidate_items) >= int(candidate_top_k):
                    return candidate_items, candidate_scores, beam_items
    return candidate_items, candidate_scores, beam_items


@torch.no_grad()
def predict_topk_items(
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
    return_beam_items: bool = False,
    return_candidate_scores: bool = False,
) -> tuple[list[list[int]], list[list[tuple[int, ...]]]] | tuple[
    list[list[int]], list[list[tuple[int, ...]]], list[list[int]]
] | tuple[list[list[int]], list[list[tuple[int, ...]]], list[list[int]], list[list[float]], list[list[float]]]:
    model.eval()
    resolved_rerank_mode = str(rerank_mode).strip().lower()
    if not rerank:
        resolved_rerank_mode = "none"
    if resolved_rerank_mode not in {"none", "dense", "hybrid"}:
        raise ValueError(f"Unsupported rerank mode: {rerank_mode!r}.")
    device = batch["event_item_ids"].device
    if getattr(model, "item_tower", None) is None:
        raise RuntimeError("inference requires a trainable item_tower.")
    event_item_embeddings = embed_item_ids_with_tower(
        model=model,
        item_feature_lookup=item_feature_lookup,
        item_ids=batch["event_item_ids"],
    )
    encoded_states = model.encode_events(
        event_item_embeddings=event_item_embeddings,
        event_action_ids=batch["event_action_ids"],
        event_time_gap_ids=batch["event_time_gap_ids"],
        event_timestamp_ids=batch["event_timestamp_ids"],
        event_weekday_ids=batch["event_weekday_ids"],
        event_timestamp_seconds=batch["event_timestamp_seconds"],
        token_type_ids=batch["token_type_ids"],
        event_mask=batch["event_mask"],
        user_id=batch["user_id"],
        user_sparse=batch.get("user_sparse"),
        user_array=batch.get("user_array"),
        user_array_mask=batch.get("user_array_mask"),
    )
    final_hidden = model.gather_last_valid_hidden(encoded_states.hidden_states, batch["event_mask"])
    final_base_hidden = model.gather_last_valid_base_hidden(encoded_states.layer_hidden_states, batch["event_mask"])
    final_queries = model.gather_last_valid_query(encoded_states.query_embeddings, batch["event_mask"])
    scored_sid_tuple_beams = _beam_scored_sid_tuples(
        model=model,
        query_hidden=final_hidden,
        query_base_hidden=final_base_hidden,
        memory_hidden_states=encoded_states.layer_hidden_states,
        memory_mask=batch["event_mask"],
        beam_size=max(1, int(beam_size)),
    )
    sid_tuple_beams = [[sid_tuple for sid_tuple, _ in sample_beam] for sample_beam in scored_sid_tuple_beams]

    beam_item_budget = 10_000_000
    rerank_over_exact_beam_items = resolved_rerank_mode != "none"
    candidate_budget = beam_item_budget if rerank_over_exact_beam_items else max(int(top_k) * 10, 200)
    candidate_item_id_batches: list[list[int]] = []
    candidate_sid_score_batches: list[list[float]] = []
    beam_item_id_batches: list[list[int]] = []
    decode_cache: dict[tuple[tuple[int, ...], bool, bool], list[int]] = {}
    for row_idx, scored_sid_tuple_beam in enumerate(scored_sid_tuple_beams):
        candidate_item_ids, candidate_sid_scores, beam_item_ids = _decode_candidate_and_beam_items(
            decoder=decoder,
            scored_sid_tuple_beam=scored_sid_tuple_beam,
            candidate_top_k=candidate_budget,
            beam_top_k=beam_item_budget if return_beam_items else 0,
            include_fallback=not rerank_over_exact_beam_items,
            use_prefix=not rerank_over_exact_beam_items,
            decode_cache=decode_cache,
        )
        interacted_items = _interacted_item_set(
            event_item_ids=batch["event_item_ids"][row_idx],
            event_mask=batch["event_mask"][row_idx],
        )
        beam_items = _filter_interacted_items(beam_item_ids, interacted_items)
        filtered_items, filtered_scores = _filter_interacted_scored_items(
            candidate_item_ids,
            candidate_sid_scores,
            interacted_items,
        )
        beam_item_id_batches.append(beam_items)
        candidate_item_id_batches.append(filtered_items)
        candidate_sid_score_batches.append(filtered_scores)

    if resolved_rerank_mode == "none":
        predictions = [candidate_item_ids[: int(top_k)] for candidate_item_ids in candidate_item_id_batches]
        if return_candidate_scores:
            empty_dense_scores = [[] for _ in predictions]
            return predictions, sid_tuple_beams, beam_item_id_batches, candidate_sid_score_batches, empty_dense_scores
        if return_beam_items:
            return predictions, sid_tuple_beams, beam_item_id_batches
        return predictions, sid_tuple_beams

    rerank_output = _rerank_candidate_batches_with_queries(
        query_embeddings=final_queries,
        candidate_item_id_batches=candidate_item_id_batches,
        model=model,
        item_feature_lookup=item_feature_lookup,
        top_k=int(top_k),
        candidate_prior_score_batches=candidate_sid_score_batches if resolved_rerank_mode == "hybrid" else None,
        dense_score_weight=float(hybrid_dense_weight),
        return_scores=bool(return_candidate_scores),
    )
    if return_candidate_scores:
        reranked_batches, candidate_prior_score_batches, candidate_dense_score_batches = rerank_output
    else:
        reranked_batches = rerank_output
        candidate_prior_score_batches = []
        candidate_dense_score_batches = []
    predictions: list[list[int]] = []
    for candidate_item_ids, reranked_items in zip(candidate_item_id_batches, reranked_batches):
        if not reranked_items:
            reranked_items = candidate_item_ids[: int(top_k)]
        predictions.append([int(item_id) for item_id in reranked_items[: int(top_k)]])
    if return_candidate_scores:
        return predictions, sid_tuple_beams, candidate_item_id_batches, candidate_prior_score_batches, candidate_dense_score_batches
    if return_beam_items:
        return predictions, sid_tuple_beams, beam_item_id_batches
    return predictions, sid_tuple_beams
