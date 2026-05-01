from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from src.baseline.adapter import add_external_baseline_to_path


def baseline_args(device: str = "cuda", maxlen: int = 101) -> argparse.Namespace:
    return argparse.Namespace(
        batch_size=2048,
        lr=0.001,
        maxlen=int(maxlen),
        hidden_units=32,
        num_blocks=1,
        num_epochs=3,
        num_heads=1,
        dropout_rate=0.2,
        l2_emb=0.0,
        device=device,
        inference_only=False,
        state_dict_path=None,
        norm_first=False,
        mm_emb_id=["81"],
        save_every_steps=500,
        resume=False,
        resume_path=None,
    )


def load_baseline_helper(
    project_root: str | Path,
    data_path: str | Path,
    device: str = "cuda",
    maxlen: int = 101,
) -> Any:
    add_external_baseline_to_path(project_root)
    from dataset import MyDataset  # type: ignore

    args = baseline_args(device=device, maxlen=maxlen)
    return MyDataset(str(data_path), args)


def build_baseline_model(
    project_root: str | Path,
    helper: Any,
    device: str = "cuda",
    maxlen: int = 101,
) -> torch.nn.Module:
    add_external_baseline_to_path(project_root)
    from model import BaselineModel  # type: ignore

    args = baseline_args(device=device, maxlen=maxlen)
    model = BaselineModel(
        helper.usernum,
        helper.itemnum,
        helper.feat_statistics,
        helper.feature_types,
        args,
    ).to(device)
    return model
