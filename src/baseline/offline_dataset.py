from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(slots=True)
class BaselineEvalSample:
    user_id: int
    seq: torch.Tensor
    token_type: torch.Tensor
    seq_feat: np.ndarray
    target_item_id: int


def build_baseline_eval_sample(
    helper: Any,
    user_id: int,
    history_item_ids: list[int],
    target_item_id: int,
) -> BaselineEvalSample:
    ext_user_sequence: list[tuple[int, dict[str, Any], int]] = []

    user_feat = helper.user_feat_dict.get(str(user_id), {})
    if user_feat:
        ext_user_sequence.insert(0, (user_id, user_feat, 2))

    for item_id in history_item_ids:
        item_feat = helper.item_feat_dict.get(str(item_id), {})
        if item_feat:
            ext_user_sequence.append((item_id, item_feat, 1))

    seq = np.zeros([helper.maxlen + 1], dtype=np.int32)
    token_type = np.zeros([helper.maxlen + 1], dtype=np.int32)
    seq_feat = np.empty([helper.maxlen + 1], dtype=object)

    idx = helper.maxlen
    for item_id, feat, type_id in reversed(ext_user_sequence):
        seq[idx] = item_id
        token_type[idx] = type_id
        seq_feat[idx] = helper.fill_missing_feat(feat, item_id)
        idx -= 1
        if idx == -1:
            break

    seq_feat = np.where(seq_feat == None, helper.feature_default_value, seq_feat)
    return BaselineEvalSample(
        user_id=user_id,
        seq=torch.from_numpy(seq),
        token_type=torch.from_numpy(token_type),
        seq_feat=seq_feat,
        target_item_id=target_item_id,
    )
