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


def _resolve_config_relative_path(
    *,
    project_root: Path,
    path_value: str | Path,
) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (project_root / path).resolve()


def resolve_rqkmeans_checkpoint_path(
    *,
    project_root: Path,
    config_dict: Mapping[str, object],
    explicit_path: str | Path | None = None,
) -> Path:
    if explicit_path is not None:
        return Path(explicit_path).expanduser().resolve()
    checkpoint_dir = config_dict.get("checkpoint_dir")
    checkpoint_filename = config_dict.get("checkpoint_filename")
    if not checkpoint_dir or not checkpoint_filename:
        raise ValueError(
            "RQ-KMeans config must provide checkpoint_dir and checkpoint_filename when --output-path is omitted."
        )
    return _resolve_config_relative_path(project_root=project_root, path_value=str(checkpoint_dir)) / str(
        checkpoint_filename
    )


def resolve_rqkmeans_semantic_paths(
    *,
    project_root: Path,
    config_dict: Mapping[str, object],
    item_sid_path: str | Path | None = None,
    sid_to_items_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> tuple[Path, Path, Path]:
    semantic_id_dir = config_dict.get("semantic_id_dir")
    item_sid_filename = config_dict.get("item_sid_filename")
    sid_to_items_filename = config_dict.get("sid_to_items_filename")
    report_filename = config_dict.get("report_filename")
    if semantic_id_dir is None:
        if item_sid_path is None or sid_to_items_path is None or report_path is None:
            raise ValueError(
                "RQ-KMeans config must provide semantic_id_dir when semantic artifact paths are not passed explicitly."
            )
    else:
        semantic_id_dir = _resolve_config_relative_path(project_root=project_root, path_value=str(semantic_id_dir))

    resolved_item_sid_path = (
        Path(item_sid_path).expanduser().resolve()
        if item_sid_path is not None
        else semantic_id_dir / str(item_sid_filename)
    )
    resolved_sid_to_items_path = (
        Path(sid_to_items_path).expanduser().resolve()
        if sid_to_items_path is not None
        else semantic_id_dir / str(sid_to_items_filename)
    )
    resolved_report_path = (
        Path(report_path).expanduser().resolve()
        if report_path is not None
        else semantic_id_dir / str(report_filename)
    )
    return resolved_item_sid_path, resolved_sid_to_items_path, resolved_report_path
