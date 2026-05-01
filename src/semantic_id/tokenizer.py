from __future__ import annotations

from collections import defaultdict
import logging

import torch
import torch.nn.functional as F


LOGGER = logging.getLogger(__name__)


@torch.no_grad()
def build_item_to_sid(
    model: torch.nn.Module,
    item_ids: list[int],
    embeddings: torch.Tensor,
    batch_size: int = 16384,
) -> dict[int, tuple[int, ...]]:
    model.eval()
    semantic_id_chunks: list[torch.Tensor] = []
    for start in range(0, embeddings.shape[0], batch_size):
        batch = embeddings[start : start + batch_size]
        semantic_id_chunks.append(model._get_codebook(batch))  # type: ignore[attr-defined]
    semantic_ids = torch.cat(semantic_id_chunks, dim=0)
    output: dict[int, tuple[int, ...]] = {}
    for item_id, row in zip(item_ids, semantic_ids.detach().cpu().tolist()):
        output[int(item_id)] = tuple(int(value) for value in row)
    return output


def _collect_collision_groups(
    item_to_sid: dict[int, tuple[int, ...]],
) -> list[list[int]]:
    grouped: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for item_id, sid_values in item_to_sid.items():
        grouped[tuple(int(value) for value in sid_values)].append(int(item_id))
    return [sorted(item_ids) for item_ids in grouped.values() if len(item_ids) > 1]


@torch.no_grad()
def _beam_candidate_semantic_ids(
    model: torch.nn.Module,
    embeddings: torch.Tensor,
    beam_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = next(model.parameters()).device
    inputs = embeddings.to(device=device, dtype=torch.float32)
    latents = model._normalize_latents(model.encode(inputs))  # type: ignore[attr-defined]
    residuals = latents.unsqueeze(1)
    costs = torch.zeros((latents.shape[0], 1), device=device, dtype=latents.dtype)
    sid_sequences = torch.empty((latents.shape[0], 1, 0), device=device, dtype=torch.long)
    codebooks = [module.codebook for module in model.quantizer.codebooks]  # type: ignore[attr-defined]

    for codebook in codebooks:
        batch_size, beam_count, embedding_dim = residuals.shape
        flat_residuals = residuals.reshape(batch_size * beam_count, embedding_dim)
        distances = torch.cdist(flat_residuals, codebook)
        topk = min(int(beam_width), int(codebook.shape[0]))
        top_costs, top_indices = torch.topk(distances, k=topk, dim=-1, largest=False)

        expanded_costs = costs.unsqueeze(-1) + top_costs.reshape(batch_size, beam_count, topk)
        selected_codes = F.embedding(top_indices.reshape(-1), codebook).reshape(batch_size, beam_count, topk, embedding_dim)
        expanded_residuals = residuals.unsqueeze(2) - selected_codes
        expanded_indices = top_indices.reshape(batch_size, beam_count, topk)
        if sid_sequences.shape[-1] == 0:
            expanded_sid = expanded_indices.unsqueeze(-1)
        else:
            expanded_sid = torch.cat(
                [
                    sid_sequences.unsqueeze(2).expand(-1, -1, topk, -1),
                    expanded_indices.unsqueeze(-1),
                ],
                dim=-1,
            )

        flat_costs = expanded_costs.reshape(batch_size, -1)
        prune_k = min(int(beam_width), int(flat_costs.shape[1]))
        costs, prune_indices = torch.topk(flat_costs, k=prune_k, dim=-1, largest=False)

        flat_residuals = expanded_residuals.reshape(batch_size, -1, embedding_dim)
        residuals = flat_residuals.gather(1, prune_indices.unsqueeze(-1).expand(-1, -1, embedding_dim))

        flat_sid = expanded_sid.reshape(batch_size, -1, expanded_sid.shape[-1])
        sid_sequences = flat_sid.gather(1, prune_indices.unsqueeze(-1).expand(-1, -1, flat_sid.shape[-1]))

    return sid_sequences.detach().cpu(), costs.detach().cpu()


def _dedupe_candidate_rows(
    sid_rows: torch.Tensor,
    cost_rows: torch.Tensor,
) -> list[list[tuple[tuple[int, ...], float]]]:
    output: list[list[tuple[tuple[int, ...], float]]] = []
    for sid_row, cost_row in zip(sid_rows.tolist(), cost_rows.tolist()):
        seen: set[tuple[int, ...]] = set()
        candidates: list[tuple[tuple[int, ...], float]] = []
        for sid_values, cost in zip(sid_row, cost_row):
            sid_tuple = tuple(int(value) for value in sid_values)
            if sid_tuple in seen:
                continue
            seen.add(sid_tuple)
            candidates.append((sid_tuple, float(cost)))
        output.append(candidates)
    return output


def _assign_unique_group_sids(
    item_ids: list[int],
    *,
    candidates_by_item: dict[int, list[tuple[tuple[int, ...], float]]],
    item_to_sid: dict[int, tuple[int, ...]],
    globally_taken_sids: set[tuple[int, ...]],
) -> dict[int, tuple[int, ...]]:
    def _sort_key(item_id: int) -> tuple[int, float, int]:
        candidates = candidates_by_item.get(item_id, [])
        candidate_count = len(candidates)
        if candidate_count <= 1:
            gap = float("inf")
        else:
            gap = float(candidates[1][1] - candidates[0][1])
        return (candidate_count, -gap, int(item_id))

    assigned: dict[int, tuple[int, ...]] = {}
    local_taken = set(globally_taken_sids)
    for item_id in sorted(item_ids, key=_sort_key):
        candidates = candidates_by_item.get(item_id, [])
        chosen_sid: tuple[int, ...] | None = None
        for sid_tuple, _ in candidates:
            if sid_tuple in local_taken:
                continue
            chosen_sid = sid_tuple
            break
        if chosen_sid is None:
            chosen_sid = candidates[0][0] if candidates else item_to_sid[int(item_id)]
        assigned[int(item_id)] = chosen_sid
        local_taken.add(chosen_sid)
    return assigned


@torch.no_grad()
def rebalance_colliding_item_to_sid(
    model: torch.nn.Module,
    item_ids: list[int],
    embeddings: torch.Tensor,
    item_to_sid: dict[int, tuple[int, ...]],
    *,
    beam_width: int = 8,
    batch_size: int = 2048,
    logger: logging.Logger | None = None,
) -> tuple[dict[int, tuple[int, ...]], dict[str, int]]:
    logger = logger or LOGGER
    collision_groups = _collect_collision_groups(item_to_sid)
    colliding_item_count = int(sum(len(group) for group in collision_groups))
    if not collision_groups or int(beam_width) <= 1:
        return item_to_sid, {
            "collision_group_count": int(len(collision_groups)),
            "colliding_item_count": colliding_item_count,
            "candidate_beam_width": int(max(1, beam_width)),
            "candidate_batch_size": int(max(1, batch_size)),
            "reassigned_item_count": 0,
            "resolved_group_count": 0,
            "unresolved_group_count": int(len(collision_groups)),
        }

    item_id_to_index = {int(item_id): row_idx for row_idx, item_id in enumerate(item_ids)}
    colliding_ids = sorted({int(item_id) for group in collision_groups for item_id in group})
    colliding_indices = torch.tensor(
        [int(item_id_to_index[item_id]) for item_id in colliding_ids],
        dtype=torch.long,
    )
    colliding_embeddings = embeddings.index_select(0, colliding_indices)

    candidates_by_item: dict[int, list[tuple[tuple[int, ...], float]]] = {}
    batch_size = max(1, int(batch_size))
    for start in range(0, colliding_embeddings.shape[0], batch_size):
        end = min(start + batch_size, colliding_embeddings.shape[0])
        batch_embeddings = colliding_embeddings[start:end]
        batch_item_ids = colliding_ids[start:end]
        sid_rows, cost_rows = _beam_candidate_semantic_ids(
            model=model,
            embeddings=batch_embeddings,
            beam_width=int(beam_width),
        )
        for item_id, candidate_rows in zip(batch_item_ids, _dedupe_candidate_rows(sid_rows, cost_rows)):
            candidates_by_item[int(item_id)] = candidate_rows
        if start == 0 or end == colliding_embeddings.shape[0]:
            logger.info(
                "Collision candidate search: processed=%d/%d beam_width=%d",
                int(end),
                int(colliding_embeddings.shape[0]),
                int(beam_width),
            )

    grouped: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for item_id, sid_values in item_to_sid.items():
        grouped[tuple(int(value) for value in sid_values)].append(int(item_id))
    globally_taken_sids = {
        tuple(int(value) for value in sid_values)
        for sid_values, grouped_item_ids in grouped.items()
        if len(grouped_item_ids) == 1
    }

    output = dict(item_to_sid)
    reassigned_item_count = 0
    resolved_group_count = 0
    unresolved_group_count = 0
    sorted_groups = sorted(collision_groups, key=lambda values: (-len(values), values))
    for group_idx, group_item_ids in enumerate(sorted_groups, start=1):
        group_assignment = _assign_unique_group_sids(
            group_item_ids,
            candidates_by_item=candidates_by_item,
            item_to_sid=item_to_sid,
            globally_taken_sids=globally_taken_sids,
        )
        assigned_unique_count = len(set(group_assignment.values()))
        if assigned_unique_count == len(group_item_ids):
            resolved_group_count += 1
        else:
            unresolved_group_count += 1
        for item_id, sid_tuple in group_assignment.items():
            if tuple(int(value) for value in sid_tuple) != tuple(int(value) for value in item_to_sid[int(item_id)]):
                reassigned_item_count += 1
            output[int(item_id)] = tuple(int(value) for value in sid_tuple)
        globally_taken_sids.update(tuple(int(value) for value in sid_values) for sid_values in group_assignment.values())
        if group_idx == 1 or group_idx % 5000 == 0 or group_idx == len(sorted_groups):
            logger.info(
                (
                    "Collision reassignment progress: groups=%d/%d colliding_items=%d "
                    "reassigned_items=%d resolved_groups=%d unresolved_groups=%d"
                ),
                int(group_idx),
                int(len(sorted_groups)),
                int(colliding_item_count),
                int(reassigned_item_count),
                int(resolved_group_count),
                int(unresolved_group_count),
            )

    return output, {
        "collision_group_count": int(len(collision_groups)),
        "colliding_item_count": int(colliding_item_count),
        "candidate_beam_width": int(beam_width),
        "candidate_batch_size": int(batch_size),
        "reassigned_item_count": int(reassigned_item_count),
        "resolved_group_count": int(resolved_group_count),
        "unresolved_group_count": int(unresolved_group_count),
    }
