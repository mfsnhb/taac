from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class SidDecoder:
    sid_to_items: dict[str, list[int]]
    candidate_items: set[int] | None = None
    fallback_items: list[int] | None = None
    decode_cache_limit: int = 200_000
    _sid_level_count: int = field(init=False, repr=False)
    _exact_to_items: dict[str, tuple[int, ...]] = field(init=False, repr=False)
    _prefix_to_items: dict[str, list[int]] = field(init=False, repr=False)
    _allowed_next_by_prefix: dict[tuple[int, ...], tuple[int, ...]] = field(init=False, repr=False)
    _default_fallback: list[int] = field(init=False, repr=False)
    _decode_cache: dict[tuple[tuple[int, ...], int, bool, bool], tuple[int, ...]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._exact_to_items = {}
        self._prefix_to_items = {}
        self._allowed_next_by_prefix = {}
        self._decode_cache = {}
        self._sid_level_count = 0
        prefix_map: dict[str, list[int]] = {}
        next_sid_values: dict[tuple[int, ...], set[int]] = {}
        for key, values in self.sid_to_items.items():
            sid_values = self._parse_key(key)
            normalized_key = self._make_key(sid_values)
            if self._sid_level_count == 0:
                self._sid_level_count = len(sid_values)
            elif len(sid_values) != self._sid_level_count:
                raise ValueError(
                    f"Inconsistent sid_to_items key length: got {len(sid_values)} and {self._sid_level_count}"
                )
            item_ids = self._prepare_items(values)
            self._exact_to_items[normalized_key] = tuple(item_ids)
            for prefix_len in range(0, len(sid_values)):
                prefix_tuple = sid_values[:prefix_len]
                next_sid_values.setdefault(prefix_tuple, set()).add(int(sid_values[prefix_len]))
            for prefix_len in range(1, len(sid_values)):
                prefix_key = self._make_key(sid_values[:prefix_len])
                prefix_map.setdefault(prefix_key, []).extend(item_ids)
        self._allowed_next_by_prefix = {
            prefix_tuple: tuple(sorted(values))
            for prefix_tuple, values in next_sid_values.items()
        }
        self._prefix_to_items = {key: self._dedupe(values) for key, values in prefix_map.items()}
        self._default_fallback = self._build_default_fallback()

    @staticmethod
    def _parse_key(key: str) -> tuple[int, ...]:
        values = tuple(int(value) for value in str(key).split("_"))
        if not values:
            raise ValueError("Empty SID key.")
        return values

    @staticmethod
    def _make_key(sid_values: tuple[int, ...]) -> str:
        return "_".join(str(int(value)) for value in sid_values)

    @staticmethod
    def _dedupe(items: list[int]) -> list[int]:
        deduped: list[int] = []
        seen: set[int] = set()
        for item_id in items:
            if item_id in seen:
                continue
            seen.add(item_id)
            deduped.append(item_id)
        return deduped

    @staticmethod
    def _dedupe_topk(items: list[int], top_k: int) -> list[int]:
        if top_k <= 0:
            return []
        deduped: list[int] = []
        seen: set[int] = set()
        for item_id in items:
            if item_id in seen:
                continue
            seen.add(item_id)
            deduped.append(item_id)
            if len(deduped) >= top_k:
                break
        return deduped

    def _prepare_items(self, items: list[int]) -> list[int]:
        prepared = [int(item_id) for item_id in items]
        if self.candidate_items is not None:
            prepared = [item_id for item_id in prepared if item_id in self.candidate_items]
        return self._dedupe(prepared)

    @staticmethod
    def _merge_topk(sources: list[list[int] | tuple[int, ...]], top_k: int) -> list[int]:
        if top_k <= 0:
            return []
        merged: list[int] = []
        seen: set[int] = set()
        for source in sources:
            for item_id in source:
                if item_id in seen:
                    continue
                seen.add(item_id)
                merged.append(item_id)
                if len(merged) >= top_k:
                    return merged
        return merged

    def _build_default_fallback(self) -> list[int]:
        if self.fallback_items is not None:
            return self._prepare_items(self.fallback_items)
        flattened: list[int] = []
        for values in self._exact_to_items.values():
            flattened.extend(values)
        return self._dedupe(flattened)

    def decode(
        self,
        sid_values: tuple[int, ...] | list[int],
        top_k: int = 10,
        include_fallback: bool = True,
        use_prefix: bool = True,
    ) -> list[int]:
        top_k = int(top_k)
        if top_k <= 0:
            return []
        sid_tuple = tuple(int(value) for value in sid_values)
        if not sid_tuple:
            return []
        level_count = min(len(sid_tuple), self._sid_level_count)
        sid_tuple = sid_tuple[:level_count]
        cache_key = (sid_tuple, top_k, bool(include_fallback), bool(use_prefix))
        cached = self._decode_cache.get(cache_key)
        if cached is not None:
            return list(cached)
        exact_key = self._make_key(sid_tuple)
        direct = self._exact_to_items.get(exact_key, ())
        if not include_fallback and not use_prefix:
            result = list(direct[:top_k])
            self._update_cache(cache_key, result)
            return result
        sources: list[list[int] | tuple[int, ...]] = [direct]
        if use_prefix:
            for prefix_len in range(level_count - 1, 0, -1):
                prefix_key = self._make_key(sid_tuple[:prefix_len])
                sources.append(self._prefix_to_items.get(prefix_key, []))
        if include_fallback:
            sources.append(self._default_fallback)
        result = self._merge_topk(sources, top_k=top_k)
        self._update_cache(cache_key, result)
        return result

    def _update_cache(self, cache_key: tuple[tuple[int, ...], int, bool, bool], result: list[int]) -> None:
        if self.decode_cache_limit <= 0:
            return
        if len(self._decode_cache) >= int(self.decode_cache_limit):
            self._decode_cache.clear()
        self._decode_cache[cache_key] = tuple(result)

    def allowed_next_sid_values(self, sid_prefix: tuple[int, ...] | list[int]) -> tuple[int, ...]:
        prefix_tuple = tuple(int(value) for value in sid_prefix)
        if len(prefix_tuple) >= self._sid_level_count:
            return ()
        return self._allowed_next_by_prefix.get(prefix_tuple, ())

