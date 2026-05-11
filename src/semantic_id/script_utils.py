from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow as pa

from src.utils.io import dump_json


def infer_sid_level_count(item_to_sid: Mapping[int, Sequence[int]]) -> int:
    first_sid = next(iter(item_to_sid.values()), None)
    if first_sid is None:
        raise ValueError("item_to_sid is empty.")
    sid_level_count = len(first_sid)
    if sid_level_count <= 0:
        raise ValueError("SID tuples must contain at least one level.")
    for sid_tuple in item_to_sid.values():
        if len(sid_tuple) != sid_level_count:
            raise ValueError("Inconsistent SID level count in item_to_sid.")
    return int(sid_level_count)


def summarize_level_usage(
    item_to_sid: Mapping[int, Sequence[int]],
    codebook_size_hint: Sequence[int] | None,
) -> list[dict[str, float | int | None]]:
    if not item_to_sid:
        return []
    sid_level_count = infer_sid_level_count(item_to_sid)
    usage: list[dict[str, float | int | None]] = []
    for sid_level in range(sid_level_count):
        used_codes = len({int(values[sid_level]) for values in item_to_sid.values()})
        total_codes = (
            int(codebook_size_hint[sid_level])
            if codebook_size_hint is not None and sid_level < len(codebook_size_hint)
            else None
        )
        usage_ratio = float(used_codes / total_codes) if total_codes and total_codes > 0 else None
        usage.append(
            {
                "level": int(sid_level + 1),
                "used_codes": int(used_codes),
                "total_codes": total_codes,
                "usage_ratio": usage_ratio,
            }
        )
    return usage


def append_unknown_sid_items(
    item_to_sid: Mapping[int, Sequence[int]],
    *,
    all_item_ids: set[int],
    unknown_sid: Sequence[int],
) -> tuple[dict[int, tuple[int, ...]], int]:
    output = {int(item_id): tuple(int(value) for value in sid_values) for item_id, sid_values in item_to_sid.items()}
    sid_level_count = infer_sid_level_count(output)
    unknown_sid_tuple = tuple(int(value) for value in unknown_sid)
    if len(unknown_sid_tuple) != sid_level_count:
        raise ValueError(
            f"unknown_sid level count ({len(unknown_sid_tuple)}) does not match item_to_sid ({sid_level_count})."
        )
    missing_item_ids = sorted(int(item_id) for item_id in all_item_ids if int(item_id) not in output)
    for item_id in missing_item_ids:
        output[int(item_id)] = unknown_sid_tuple
    output[0] = unknown_sid_tuple
    return output, len(missing_item_ids)


def build_item_sid_table(item_to_sid: Mapping[int, Sequence[int]]) -> pa.Table:
    sid_level_count = infer_sid_level_count(item_to_sid)
    item_ids = list(item_to_sid.keys())
    table_columns: dict[str, list[int]] = {"item_id": [int(item_id) for item_id in item_ids]}
    for sid_idx in range(sid_level_count):
        table_columns[f"sid_{sid_idx + 1}"] = [int(item_to_sid[item_id][sid_idx]) for item_id in item_ids]
    return pa.table(table_columns)


def resolve_input_l2_normalize(config_dict: Mapping[str, object]) -> bool:
    if "input_l2_normalize" in config_dict:
        return bool(config_dict["input_l2_normalize"])
    return bool(config_dict.get("l2_normalize", False))


def write_run_manifest(
    *,
    logger: logging.Logger,
    path: Path,
    manifest: dict[str, object],
) -> None:
    dump_json(path, manifest)
    logger.info("Run manifest: %s", manifest)
