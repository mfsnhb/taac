from __future__ import annotations

from collections import defaultdict

def summarize_sid_collisions(
    item_to_sid: dict[int, tuple[int, ...]],
    key_levels: int | None = None,
) -> dict[str, float | int]:
    if not item_to_sid:
        return {
            "item_count": 0,
            "unique_sid_count": 0,
            "collision_count": 0,
            "collision_ratio": 0.0,
            "bucket_mean": 0.0,
            "bucket_median": 0.0,
            "bucket_p95": 0.0,
            "bucket_max": 0,
        }

    sid_groups: dict[tuple[int, ...], int] = defaultdict(int)
    for sid_values in item_to_sid.values():
        sid_tuple = tuple(int(value) for value in sid_values)
        if key_levels is not None:
            if key_levels <= 0:
                raise ValueError(f"key_levels must be > 0 when provided, got {key_levels}")
            if len(sid_tuple) < key_levels:
                raise ValueError(
                    f"SID tuple length ({len(sid_tuple)}) is smaller than key_levels ({key_levels})."
                )
            sid_tuple = sid_tuple[:key_levels]
        sid_groups[sid_tuple] += 1

    bucket_sizes = sorted(sid_groups.values())
    item_count = len(item_to_sid)
    unique_sid_count = len(sid_groups)
    collision_count = item_count - unique_sid_count
    p95_index = max(0, int(0.95 * len(bucket_sizes)) - 1)
    return {
        "item_count": int(item_count),
        "unique_sid_count": int(unique_sid_count),
        "collision_count": int(collision_count),
        "collision_ratio": float(collision_count / item_count),
        "bucket_mean": float(item_count / unique_sid_count),
        "bucket_median": float(bucket_sizes[len(bucket_sizes) // 2]),
        "bucket_p95": float(bucket_sizes[p95_index]),
        "bucket_max": int(bucket_sizes[-1]),
    }


def build_sid_to_items(
    item_to_sid: dict[int, tuple[int, ...]],
    key_levels: int | None = None,
) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = defaultdict(list)
    if key_levels is not None and key_levels <= 0:
        raise ValueError("key_levels must be positive when provided")
    for item_id, sid_values in item_to_sid.items():
        if int(item_id) <= 0:
            continue
        if key_levels is None:
            key_values = sid_values
        else:
            if len(sid_values) < key_levels:
                raise ValueError(
                    f"SID tuple length ({len(sid_values)}) is smaller than key_levels ({key_levels})."
                )
            key_values = sid_values[:key_levels]
        sid_key = "_".join(str(int(value)) for value in key_values)
        mapping[sid_key].append(item_id)
    return dict(mapping)
