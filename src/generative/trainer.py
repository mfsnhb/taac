from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.generative.item_tower import ItemFeatureLookup, embed_item_ids_with_tower


def _gst_seen_negative_mask(
    *,
    event_item_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    negative_item_ids: torch.Tensor | None,
) -> torch.Tensor | None:
    if negative_item_ids is None or int(negative_item_ids.numel()) == 0:
        return None
    query_positions = torch.nonzero(loss_mask, as_tuple=False)
    if int(query_positions.shape[0]) == 0:
        return None
    query_batch_indices = query_positions[:, 0]
    query_position_indices = query_positions[:, 1]
    query_event_item_ids = event_item_ids.index_select(0, query_batch_indices)
    positions = torch.arange(event_item_ids.shape[1], device=event_item_ids.device).unsqueeze(0)
    visible = positions <= query_position_indices.unsqueeze(1)
    seen_item_ids = query_event_item_ids.masked_fill(~visible, 0)
    seen_item_ids = seen_item_ids.masked_fill(seen_item_ids <= 0, 0)
    chunks: list[torch.Tensor] = []
    for start_idx in range(0, int(negative_item_ids.numel()), 512):
        chunk = negative_item_ids[start_idx : start_idx + 512]
        chunks.append(seen_item_ids.unsqueeze(-1).eq(chunk.view(1, 1, -1)).any(dim=1))
    return torch.cat(chunks, dim=1)


@dataclass(slots=True)
class TrainReport:
    loss: float
    positive_loss: float
    negative_loss: float
    masked_token_accuracy: float
    supervised_tokens: int
    negative_supervised_tokens: int


@dataclass(slots=True)
class GSTTrainReport:
    loss: float
    sid_loss: float
    infonce_loss: float
    supervised_positions: int
    sid_level_losses: tuple[float, ...]
    sid_level_hit10: tuple[float, ...]


@dataclass(slots=True)
class ItemEmbeddingTrainReport:
    loss: float
    tokenizer_loss: float
    retrieval_loss: float
    supervised_positions: int


def _weighted_mean(losses: torch.Tensor, sample_weight: torch.Tensor | None) -> torch.Tensor:
    if sample_weight is None:
        return losses.mean()
    weights = sample_weight.to(device=losses.device, dtype=losses.dtype)
    return (losses * weights).sum() / weights.sum().clamp_min(1e-12)


def _gst_infonce_loss(
    query_embeddings: torch.Tensor,
    target_embeddings: torch.Tensor,
    target_item_ids: torch.Tensor,
    temperature: float,
    target_logq: torch.Tensor | None = None,
    negative_embeddings: torch.Tensor | None = None,
    negative_item_ids: torch.Tensor | None = None,
    negative_logq: torch.Tensor | None = None,
    seen_negative_mask: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if int(query_embeddings.shape[0]) == 0:
        return query_embeddings.new_zeros(())

    positive_logits = (query_embeddings * target_embeddings).sum(dim=-1, keepdim=True) / float(temperature)
    if target_logq is not None:
        positive_logits = positive_logits - target_logq.to(dtype=positive_logits.dtype).unsqueeze(-1)

    if negative_embeddings is not None and negative_item_ids is not None and int(negative_embeddings.shape[0]) > 0:
        negative_logits = torch.matmul(query_embeddings, negative_embeddings.T) / float(temperature)
        if negative_logq is not None:
            negative_logits = negative_logits - negative_logq.to(dtype=negative_logits.dtype).unsqueeze(0)
        same_item_mask = negative_item_ids.unsqueeze(0).eq(target_item_ids.unsqueeze(1))
        if seen_negative_mask is not None:
            same_item_mask = same_item_mask | seen_negative_mask.to(device=same_item_mask.device, dtype=torch.bool)
        negative_logits = negative_logits.masked_fill(same_item_mask, torch.finfo(negative_logits.dtype).min)
        logits = torch.cat([positive_logits, negative_logits], dim=1)
        labels = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.long)
        return _weighted_mean(F.cross_entropy(logits, labels, reduction="none"), sample_weight)

    similarity_matrix = torch.matmul(query_embeddings, target_embeddings.T) / float(temperature)
    if target_logq is not None:
        similarity_matrix = similarity_matrix - target_logq.to(dtype=similarity_matrix.dtype).unsqueeze(0)
    labels = torch.arange(similarity_matrix.shape[0], device=similarity_matrix.device, dtype=torch.long)
    return _weighted_mean(F.cross_entropy(similarity_matrix, labels, reduction="none"), sample_weight)


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    exposure_negative_loss_weight: float = 1.0,
    epoch_index: int = 1,
    total_epochs: int = 1,
    log_every_steps: int = 200,
    logger: logging.Logger | None = None,
) -> TrainReport:
    model.train()

    total_loss = 0.0
    total_positive_loss = 0.0
    total_negative_loss = 0.0
    total_correct = 0.0
    total_supervised_tokens = 0.0
    total_negative_supervised_tokens = 0.0
    steps = 0

    for batch in loader:
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(
            encoder_input_tokens=batch.get("encoder_tokens"),
            encoder_input_mask=batch.get("encoder_mask"),
            decoder_input_tokens=batch["decoder_input_tokens"],
            decoder_input_mask=batch["decoder_input_mask"],
            user_id=batch["user_id"],
            user_sparse=batch.get("user_sparse"),
            user_array=batch.get("user_array"),
            user_array_mask=batch.get("user_array_mask"),
        )
        targets = batch["decoder_target_tokens"]
        positive_mask = batch["decoder_loss_mask"]
        negative_mask = batch.get("decoder_negative_loss_mask")
        if negative_mask is None:
            negative_mask = torch.zeros_like(positive_mask, dtype=torch.bool)
        positive_mask_float = positive_mask.to(dtype=logits.dtype)
        negative_mask_float = negative_mask.to(dtype=logits.dtype)
        token_losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).reshape_as(targets)
        positive_supervised = positive_mask_float.sum()
        negative_supervised = negative_mask_float.sum()
        if float((positive_supervised + negative_supervised).item()) <= 0.0:
            continue
        positive_loss = logits.new_zeros(())
        if float(positive_supervised.item()) > 0.0:
            positive_loss = (token_losses * positive_mask_float).sum() / positive_supervised

        negative_loss = logits.new_zeros(())
        if float(negative_supervised.item()) > 0.0:
            target_probs = torch.softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            target_probs = target_probs.clamp(min=1e-6, max=1.0 - 1e-6)
            negative_token_losses = -torch.log1p(-target_probs)
            negative_loss = (negative_token_losses * negative_mask_float).sum() / negative_supervised

        loss = positive_loss + float(exposure_negative_loss_weight) * negative_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch={epoch_index} step={steps + 1}: {float(loss.detach().cpu())}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            predictions = logits.argmax(dim=-1)
            correct = ((predictions == targets) & positive_mask).sum().item()
            supervised_count = positive_mask.sum().item()
            negative_supervised_count = negative_mask.sum().item()
            total_correct += float(correct)
            total_supervised_tokens += float(supervised_count)
            total_negative_supervised_tokens += float(negative_supervised_count)

        total_loss += float(loss.item())
        total_positive_loss += float(positive_loss.item())
        total_negative_loss += float(negative_loss.item())
        steps += 1

        if logger is not None and (steps == 1 or steps % max(1, int(log_every_steps)) == 0):
            running_acc = total_correct / max(total_supervised_tokens, 1.0)
            logger.info(
                (
                    "Epoch %d/%d step %d loss=%.6f pos_loss=%.6f neg_loss=%.6f "
                    "masked_acc=%.6f pos_tokens=%d neg_tokens=%d"
                ),
                epoch_index,
                total_epochs,
                steps,
                float(loss.item()),
                float(positive_loss.item()),
                float(negative_loss.item()),
                float(running_acc),
                int(total_supervised_tokens),
                int(total_negative_supervised_tokens),
            )

    if steps == 0:
        return TrainReport(
            loss=0.0,
            positive_loss=0.0,
            negative_loss=0.0,
            masked_token_accuracy=0.0,
            supervised_tokens=0,
            negative_supervised_tokens=0,
        )

    return TrainReport(
        loss=total_loss / steps,
        positive_loss=total_positive_loss / steps,
        negative_loss=total_negative_loss / steps,
        masked_token_accuracy=total_correct / max(total_supervised_tokens, 1.0),
        supervised_tokens=int(total_supervised_tokens),
        negative_supervised_tokens=int(total_negative_supervised_tokens),
    )


def train_one_epoch_gst(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    item_feature_lookup: ItemFeatureLookup,
    sid_loss_weight: float = 1.0,
    infonce_loss_weight: float = 1.0,
    infonce_temperature: float = 0.1,
    epoch_index: int = 1,
    total_epochs: int = 1,
    log_every_steps: int = 200,
    logger: logging.Logger | None = None,
) -> GSTTrainReport:
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=str(device).startswith("cuda"))

    total_loss = 0.0
    total_sid_loss = 0.0
    total_infonce_loss = 0.0
    total_supervised_positions = 0.0
    sid_level_loss_sums = [0.0 for _ in range(int(getattr(model, "num_sid_levels", 0)))]
    sid_level_hit_sums = [0.0 for _ in range(int(getattr(model, "num_sid_levels", 0)))]
    sid_level_hit_denoms = [0.0 for _ in range(int(getattr(model, "num_sid_levels", 0)))]
    steps = 0
    use_item_tower = getattr(model, "item_tower", None) is not None
    if not use_item_tower:
        raise RuntimeError("GST training requires a trainable item_tower.")

    def lookup_item_embeddings(item_ids: torch.Tensor, *, tower: str) -> torch.Tensor:
        return embed_item_ids_with_tower(
            model=model,
            item_feature_lookup=item_feature_lookup,
            item_ids=item_ids,
            tower=tower,
        )

    for batch in loader:
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=str(device).startswith("cuda")):
            event_item_embeddings = lookup_item_embeddings(batch["event_item_ids"], tower="retrieval")
            target_item_embeddings = lookup_item_embeddings(batch["target_item_ids"], tower="retrieval")
            negative_item_embeddings = None
            if "infonce_negative_item_ids" in batch:
                negative_item_embeddings = lookup_item_embeddings(batch["infonce_negative_item_ids"], tower="retrieval")

            output = model(
                event_item_embeddings=event_item_embeddings,
                event_action_ids=batch["event_action_ids"],
                event_time_gap_ids=batch["event_time_gap_ids"],
                token_type_ids=batch["token_type_ids"],
                event_mask=batch["event_mask"],
                user_id=batch["user_id"],
                target_sid_values=batch["target_sid_values"],
                user_sparse=batch.get("user_sparse"),
                user_array=batch.get("user_array"),
                user_array_mask=batch.get("user_array_mask"),
            )
            loss_mask = batch["loss_mask"]
            loss_mask = loss_mask & batch["event_mask"]
            supervised_positions = int(loss_mask.sum().item())
            if supervised_positions <= 0:
                continue

            masked_weights = batch["target_loss_weights"][loss_mask]
            sid_level_losses: list[torch.Tensor] = []
            sid_level_hit10_values: list[float] = []
            for level_idx, level_logits in enumerate(output.sid_logits_by_level):
                target_sid = batch["target_sid_values"][..., level_idx]
                masked_logits = level_logits[loss_mask]
                masked_targets = target_sid[loss_mask]
                level_loss = _weighted_mean(F.cross_entropy(masked_logits, masked_targets, reduction="none"), masked_weights)
                sid_level_losses.append(level_loss)

                top_k = min(10, int(masked_logits.shape[-1]))
                top_indices = torch.topk(masked_logits, k=top_k, dim=-1).indices
                hits = (top_indices == masked_targets.unsqueeze(-1)).any(dim=-1).float().mean().item()
                sid_level_hit10_values.append(float(hits))

            sid_loss = torch.stack(sid_level_losses).sum() if sid_level_losses else event_item_embeddings.new_zeros(())

            masked_query = output.query_embeddings[loss_mask]
            normalized_targets = F.normalize(target_item_embeddings, p=2.0, dim=-1, eps=1e-12)
            masked_target_embeddings = normalized_targets[loss_mask]
            masked_target_item_ids = batch["target_item_ids"][loss_mask]
            masked_positive_logq = None
            if "positive_logq" in batch:
                masked_positive_logq = batch["positive_logq"][loss_mask]
            normalized_negative_embeddings = None
            negative_item_ids = None
            negative_logq = None
            if negative_item_embeddings is not None:
                normalized_negative_embeddings = F.normalize(negative_item_embeddings, p=2.0, dim=-1, eps=1e-12)
                negative_item_ids = batch["infonce_negative_item_ids"]
                negative_logq = batch.get("negative_logq")
            seen_negative_mask = _gst_seen_negative_mask(
                event_item_ids=batch["event_item_ids"],
                loss_mask=loss_mask,
                negative_item_ids=negative_item_ids,
            )
            infonce_loss = _gst_infonce_loss(
                query_embeddings=masked_query,
                target_embeddings=masked_target_embeddings,
                target_item_ids=masked_target_item_ids,
                temperature=float(infonce_temperature),
                target_logq=masked_positive_logq,
                negative_embeddings=normalized_negative_embeddings,
                negative_item_ids=negative_item_ids,
                negative_logq=negative_logq,
                seen_negative_mask=seen_negative_mask,
                sample_weight=masked_weights,
            )
            loss = float(sid_loss_weight) * sid_loss + float(infonce_loss_weight) * infonce_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item())
        total_sid_loss += float(sid_loss.item())
        total_infonce_loss += float(infonce_loss.item())
        total_supervised_positions += float(supervised_positions)
        for level_idx, level_loss in enumerate(sid_level_losses):
            sid_level_loss_sums[level_idx] += float(level_loss.item())
            sid_level_hit_sums[level_idx] += float(sid_level_hit10_values[level_idx]) * float(supervised_positions)
            sid_level_hit_denoms[level_idx] += float(supervised_positions)
        steps += 1

        if logger is not None and (steps == 1 or steps % max(1, int(log_every_steps)) == 0):
            level_loss_log = " ".join(
                f"sid{level_idx + 1}_loss={float(level_loss.item()):.6f}"
                for level_idx, level_loss in enumerate(sid_level_losses)
            )
            level_hit_log = " ".join(
                f"sid{level_idx + 1}_hit10={float(sid_level_hit10_values[level_idx]):.6f}"
                for level_idx in range(len(sid_level_hit10_values))
            )
            logger.info(
                (
                    "Epoch %d/%d step %d loss=%.6f sid_loss=%.6f infonce=%.6f "
                    "supervised_positions=%d %s %s"
                ),
                epoch_index,
                total_epochs,
                steps,
                float(loss.item()),
                float(sid_loss.item()),
                float(infonce_loss.item()),
                supervised_positions,
                level_loss_log,
                level_hit_log,
            )

    if steps == 0:
        return GSTTrainReport(
            loss=0.0,
            sid_loss=0.0,
            infonce_loss=0.0,
            supervised_positions=0,
            sid_level_losses=tuple(0.0 for _ in sid_level_loss_sums),
            sid_level_hit10=tuple(0.0 for _ in sid_level_hit_sums),
        )

    sid_level_hit10 = tuple(
        sid_level_hit_sums[level_idx] / max(sid_level_hit_denoms[level_idx], 1.0)
        for level_idx in range(len(sid_level_hit_sums))
    )
    return GSTTrainReport(
        loss=total_loss / steps,
        sid_loss=total_sid_loss / steps,
        infonce_loss=total_infonce_loss / steps,
        supervised_positions=int(total_supervised_positions),
        sid_level_losses=tuple(value / steps for value in sid_level_loss_sums),
        sid_level_hit10=sid_level_hit10,
    )


def train_one_epoch_item_embeddings(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    item_feature_lookup: ItemFeatureLookup,
    infonce_temperature: float = 0.02,
    epoch_index: int = 1,
    total_epochs: int = 1,
    log_every_steps: int = 200,
    logger: logging.Logger | None = None,
) -> ItemEmbeddingTrainReport:
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=str(device).startswith("cuda"))
    use_item_tower = getattr(model, "item_tower", None) is not None
    if not use_item_tower:
        raise RuntimeError("Item embedding pretraining requires a trainable item_tower.")

    def lookup_item_embeddings(item_ids: torch.Tensor) -> torch.Tensor:
        return embed_item_ids_with_tower(
            model=model,
            item_feature_lookup=item_feature_lookup,
            item_ids=item_ids,
            tower="tokenizer",
        )

    total_loss = 0.0
    total_supervised_positions = 0.0
    steps = 0

    for batch in loader:
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=str(device).startswith("cuda")):
            event_item_embeddings = lookup_item_embeddings(batch["event_item_ids"])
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
            loss_mask = batch["loss_mask"] & batch["event_mask"]
            supervised_positions = int(loss_mask.sum().item())
            if supervised_positions <= 0:
                continue

            query_embeddings = encoded_states.query_embeddings[loss_mask]
            sample_weight = batch["target_loss_weights"][loss_mask]
            target_item_ids = batch["target_item_ids"].to(dtype=torch.long)
            masked_target_item_ids = target_item_ids[loss_mask]
            positive_logq = None
            if "positive_logq" in batch:
                positive_logq = batch["positive_logq"][loss_mask]
            negative_item_ids = batch.get("infonce_negative_item_ids")
            negative_logq = batch.get("negative_logq")
            seen_negative_mask = _gst_seen_negative_mask(
                event_item_ids=batch["event_item_ids"],
                loss_mask=loss_mask,
                negative_item_ids=negative_item_ids,
            )

            target_embeddings = lookup_item_embeddings(target_item_ids)
            masked_target_embeddings = target_embeddings[loss_mask]
            negative_embeddings = None
            if negative_item_ids is not None:
                negative_embeddings = lookup_item_embeddings(negative_item_ids)
            loss = _gst_infonce_loss(
                query_embeddings=query_embeddings,
                target_embeddings=F.normalize(masked_target_embeddings, p=2.0, dim=-1, eps=1e-12),
                target_item_ids=masked_target_item_ids,
                temperature=float(infonce_temperature),
                target_logq=positive_logq,
                negative_embeddings=(
                    None
                    if negative_embeddings is None
                    else F.normalize(negative_embeddings, p=2.0, dim=-1, eps=1e-12)
                ),
                negative_item_ids=negative_item_ids,
                negative_logq=negative_logq,
                seen_negative_mask=seen_negative_mask,
                sample_weight=sample_weight,
            )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite item embedding pretraining loss at epoch={epoch_index} step={steps + 1}: "
                f"{float(loss.detach().cpu())}"
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer_finite = True
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                optimizer_finite = False
                break
        if not optimizer_finite:
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            continue
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item())
        total_supervised_positions += float(supervised_positions)
        steps += 1

        if logger is not None and (steps == 1 or steps % max(1, int(log_every_steps)) == 0):
            logger.info(
                "Epoch %d/%d step %d tokenizer_loss=%.6f supervised_positions=%d",
                epoch_index,
                total_epochs,
                steps,
                float(loss.item()),
                supervised_positions,
            )

    if steps == 0:
        return ItemEmbeddingTrainReport(
            loss=0.0,
            tokenizer_loss=0.0,
            retrieval_loss=0.0,
            supervised_positions=0,
        )
    average_loss = total_loss / steps
    return ItemEmbeddingTrainReport(
        loss=average_loss,
        tokenizer_loss=average_loss,
        retrieval_loss=0.0,
        supervised_positions=int(total_supervised_positions),
    )
