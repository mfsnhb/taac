from __future__ import annotations

import argparse
import hashlib
import importlib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from _bootstrap import bootstrap

bootstrap()

from src.baseline.candidate_embeddings import build_candidate_embeddings
from src.baseline.evaluator import evaluate_topk_predictions
from src.baseline.modeling import build_baseline_model, load_baseline_helper
from src.baseline.offline_dataset import build_baseline_eval_sample
from src.generative.dataset import filter_events_with_sid
from src.generative.script_utils import load_item_to_sid
from src.utils.io import dump_json
from src.utils.logging import setup_logging



def _candidate_cache_path(
    cache_dir: str | Path,
    checkpoint_path: str | Path,
    candidate_artifact_paths: list[str | Path],
    candidate_source: str,
    maxlen: int,
    use_fp16: bool,
) -> Path:
    checkpoint = Path(checkpoint_path).resolve()
    hasher = hashlib.sha256()

    checkpoint_stat = checkpoint.stat()
    hasher.update(
        f"checkpoint:{checkpoint}:{checkpoint_stat.st_size}:{checkpoint_stat.st_mtime_ns}".encode("utf-8")
    )
    hasher.update(
        f"candidate_source:{candidate_source};maxlen:{int(maxlen)};fp16:{int(use_fp16)}".encode("utf-8")
    )

    for artifact_path in candidate_artifact_paths:
        artifact = Path(artifact_path).resolve()
        if artifact.is_file():
            file_stat = artifact.stat()
            hasher.update(
                f"{artifact.name}:{file_stat.st_size}:{file_stat.st_mtime_ns}".encode("utf-8")
            )
            continue
        artifact_files = sorted(artifact.rglob("*.parquet"))
        if not artifact_files:
            raise ValueError(f"No parquet candidate files found under {artifact}")
        for file_path in artifact_files:
            file_stat = file_path.stat()
            relative = file_path.relative_to(artifact)
            hasher.update(
                f"{artifact.name}/{relative}:{file_stat.st_size}:{file_stat.st_mtime_ns}".encode("utf-8")
            )

    key = hasher.hexdigest()[:20]
    return Path(cache_dir) / f"candidate_emb_{key}.pt"


def _load_candidate_embeddings_cache(cache_path: str | Path) -> tuple[list[int], torch.Tensor]:
    cache = Path(cache_path)
    payload = torch.load(cache, map_location=torch.device("cpu"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid cache payload in {cache}, expected dict.")
    if "candidate_item_ids" not in payload or "candidate_embeddings" not in payload:
        raise ValueError(f"Invalid cache payload in {cache}, missing required keys.")

    candidate_item_ids = [int(item_id) for item_id in payload["candidate_item_ids"]]
    candidate_embeddings = payload["candidate_embeddings"]
    if not isinstance(candidate_embeddings, torch.Tensor):
        candidate_embeddings = torch.as_tensor(candidate_embeddings)
    candidate_embeddings = candidate_embeddings.detach().cpu()
    if candidate_embeddings.ndim != 2:
        raise ValueError(f"Invalid candidate embedding rank from cache {cache}: {candidate_embeddings.shape}")
    if candidate_embeddings.shape[0] != len(candidate_item_ids):
        raise ValueError(
            f"Cache size mismatch in {cache}: "
            f"embeddings={candidate_embeddings.shape[0]} item_ids={len(candidate_item_ids)}"
        )
    return candidate_item_ids, candidate_embeddings


def _save_candidate_embeddings_cache(
    cache_path: str | Path,
    candidate_item_ids: list[int],
    candidate_embeddings: torch.Tensor,
) -> None:
    cache = Path(cache_path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "candidate_item_ids": [int(item_id) for item_id in candidate_item_ids],
        "candidate_embeddings": candidate_embeddings.detach().cpu(),
    }
    torch.save(payload, cache)


def _import_faiss() -> Any:
    try:
        return importlib.import_module("faiss")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Faiss retrieval requested but `faiss` is not installed. "
            "Install it with `conda install -c pytorch faiss-cpu`."
        ) from exc


def _infer_maxlen_from_state_dict(state_dict: dict[str, torch.Tensor]) -> int | None:
    pos_emb = state_dict.get("pos_emb.weight")
    if isinstance(pos_emb, torch.Tensor) and pos_emb.ndim == 2 and pos_emb.shape[0] > 1:
        rows = int(pos_emb.shape[0])
        if rows % 2 == 1:
            # Official baseline defines pos_emb as Embedding(2 * maxlen + 1, ...).
            return int((rows - 1) // 2)
        return int(rows - 1)
    return None


@torch.no_grad()
def _encode_user_embeddings(
    model: torch.nn.Module,
    helper: Any,
    item_to_sid: dict[int, tuple[int, ...]],
    seq_path: str | Path,
    click_action: int,
    device: str,
    batch_size: int,
    scanner_batch_size: int,
) -> tuple[torch.Tensor, list[int]]:
    import pyarrow.dataset as ds

    seq_batch: list[torch.Tensor] = []
    token_type_batch: list[torch.Tensor] = []
    seq_feat_batch: list[np.ndarray] = []
    query_embeddings: list[torch.Tensor] = []
    targets: list[int] = []

    dataset = ds.dataset(str(seq_path), format="parquet")
    scanner = dataset.scanner(columns=["user_id", "seq"], batch_size=int(scanner_batch_size))
    total_batches = (dataset.count_rows() + int(scanner_batch_size) - 1) // int(scanner_batch_size)

    for batch in tqdm(scanner.to_batches(), total=total_batches, desc="Encoding users"):
        for row in batch.to_pylist():
            user_id = row.get("user_id")
            seq = row.get("seq")
            if user_id is None or not seq:
                continue
            events = filter_events_with_sid(seq=seq, item_to_sid=item_to_sid)
            click_positions = [
                idx for idx, (_, _, action_type, _) in enumerate(events) if int(action_type) == int(click_action)
            ]
            if not click_positions:
                continue
            target_idx = click_positions[-1]
            history_item_ids = [int(item_id) for item_id, _, _, _ in events[:target_idx]][-int(helper.maxlen) :]
            if not history_item_ids:
                continue
            built = build_baseline_eval_sample(
                helper=helper,
                user_id=int(user_id),
                history_item_ids=history_item_ids,
                target_item_id=int(events[target_idx][0]),
            )
            seq_batch.append(built.seq)
            token_type_batch.append(built.token_type)
            seq_feat_batch.append(built.seq_feat)
            targets.append(built.target_item_id)

            if len(seq_batch) >= batch_size:
                seq_tensor = torch.stack(seq_batch, dim=0).to(device)
                token_type_tensor = torch.stack(token_type_batch, dim=0).to(device)
                batch_embedding = model.predict(seq_tensor, seq_feat_batch, token_type_tensor).detach().cpu()
                query_embeddings.append(batch_embedding)
                seq_batch.clear()
                token_type_batch.clear()
                seq_feat_batch.clear()

    if seq_batch:
        seq_tensor = torch.stack(seq_batch, dim=0).to(device)
        token_type_tensor = torch.stack(token_type_batch, dim=0).to(device)
        batch_embedding = model.predict(seq_tensor, seq_feat_batch, token_type_tensor).detach().cpu()
        query_embeddings.append(batch_embedding)

    if not query_embeddings:
        raise ValueError("No query embeddings were built from seq parquet.")

    return torch.cat(query_embeddings, dim=0), targets


@torch.no_grad()
def _retrieve_topk_with_torch(
    candidate_embeddings: torch.Tensor,
    query_embeddings: torch.Tensor,
    top_k: int,
    device: str,
    batch_size: int,
) -> list[list[int]]:
    candidate_on_device = candidate_embeddings.to(device)
    candidate_t = candidate_on_device.transpose(0, 1).contiguous()
    topk_indices: list[list[int]] = []
    query_dtype = candidate_on_device.dtype

    for start in tqdm(range(0, query_embeddings.shape[0], batch_size), desc="Retrieving (torch)"):
        end = min(start + batch_size, query_embeddings.shape[0])
        query_batch = query_embeddings[start:end].to(device=device, dtype=query_dtype)
        scores = torch.matmul(query_batch, candidate_t)
        batch_topk = torch.topk(scores, k=top_k, dim=1).indices.detach().cpu().tolist()
        topk_indices.extend(batch_topk)

    return topk_indices


def _retrieve_topk_with_faiss(
    candidate_embeddings: torch.Tensor,
    query_embeddings: torch.Tensor,
    top_k: int,
    batch_size: int,
    index_type: str,
    hnsw_m: int,
    hnsw_ef_construction: int,
    hnsw_ef_search: int,
) -> list[list[int]]:
    faiss = _import_faiss()
    candidate_np = np.ascontiguousarray(candidate_embeddings.detach().cpu().numpy(), dtype=np.float32)
    query_np = np.ascontiguousarray(query_embeddings.detach().cpu().numpy(), dtype=np.float32)

    if candidate_np.ndim != 2:
        raise ValueError(f"Candidate embedding shape must be 2D, got {candidate_np.shape}.")
    if query_np.ndim != 2:
        raise ValueError(f"Query embedding shape must be 2D, got {query_np.shape}.")

    dim = int(candidate_np.shape[1])
    if index_type == "flat":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, int(hnsw_m), faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = int(hnsw_ef_construction)
        index.hnsw.efSearch = int(max(hnsw_ef_search, top_k))
    else:
        raise ValueError(f"Unsupported faiss index type: {index_type}")

    index.add(candidate_np)
    topk_indices: list[list[int]] = []
    for start in tqdm(range(0, query_np.shape[0], batch_size), desc=f"Retrieving (faiss-{index_type})"):
        end = min(start + batch_size, query_np.shape[0])
        _, batch_idx = index.search(query_np[start:end], top_k)
        topk_indices.extend(batch_idx.tolist())

    return topk_indices


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--seq-path", required=True)
    parser.add_argument("--item-sid-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--maxlen", type=int)
    parser.add_argument("--encode-batch-size", type=int, default=512)
    parser.add_argument("--scanner-batch-size", type=int, default=100000)
    parser.add_argument("--click-action", type=int, default=1)
    parser.add_argument("--score-batch-size", type=int, default=512)
    parser.add_argument("--retrieval-backend", choices=["torch", "faiss"], default="torch")
    parser.add_argument("--faiss-index-type", choices=["hnsw", "flat"], default="hnsw")
    parser.add_argument("--faiss-hnsw-m", type=int, default=64)
    parser.add_argument("--faiss-ef-construction", type=int, default=1280)
    parser.add_argument("--faiss-ef-search", type=int, default=640)
    parser.add_argument("--candidate-emb-batch-size", type=int, default=8192)
    parser.add_argument("--candidate-scanner-batch-size", type=int, default=200000)
    parser.add_argument("--candidate-emb-fp16", action="store_true")
    parser.add_argument("--candidate-emb-cache-dir", default="outputs/baseline_eval/cache")
    parser.add_argument("--disable-candidate-emb-cache", action="store_true")
    parser.add_argument(
        "--candidate-source",
        choices=["all_items", "official_candidate"],
        default="all_items",
    )
    parser.add_argument("--candidate-path")
    args = parser.parse_args()

    setup_logging()
    project_root = Path(args.project_root).resolve()
    runtime_device = str(args.device)
    if runtime_device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available in current runtime, falling back to CPU for evaluation.")
        runtime_device = "cpu"

    state_dict = torch.load(args.checkpoint, map_location=torch.device(runtime_device))
    if "model" in state_dict:
        state_dict = state_dict["model"]

    maxlen = int(args.maxlen) if args.maxlen is not None else _infer_maxlen_from_state_dict(state_dict)
    if maxlen is None:
        maxlen = 101

    helper = load_baseline_helper(project_root, args.data_path, device=runtime_device, maxlen=maxlen)
    item_to_sid = load_item_to_sid(args.item_sid_path)
    model = build_baseline_model(project_root, helper, device=runtime_device, maxlen=maxlen)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    candidate_source = str(args.candidate_source)
    candidate_path = (
        Path(args.candidate_path).resolve()
        if args.candidate_path
        else Path(args.data_path) / "candidate"
    )
    if candidate_source == "all_items":
        candidate_artifact_paths = [
            Path(args.data_path) / "item_feat",
            Path(args.data_path) / "mm_emb",
            Path(args.data_path) / "indexer.pkl",
        ]
    else:
        candidate_artifact_paths = [candidate_path]
    cache_enabled = not bool(args.disable_candidate_emb_cache)
    candidate_cache_path: Path | None = None
    candidate_fp16 = bool(args.candidate_emb_fp16 and runtime_device.startswith("cuda"))
    print(
        f"Candidate source: {candidate_source} artifacts={[str(Path(path)) for path in candidate_artifact_paths]}"
    )

    if cache_enabled:
        candidate_cache_path = _candidate_cache_path(
            cache_dir=args.candidate_emb_cache_dir,
            checkpoint_path=args.checkpoint,
            candidate_artifact_paths=[str(path) for path in candidate_artifact_paths],
            candidate_source=candidate_source,
            maxlen=maxlen,
            use_fp16=candidate_fp16,
        )
        if candidate_cache_path.exists():
            print(f"Loading cached candidate embeddings from {candidate_cache_path}")
            candidate_item_ids, candidate_embeddings = _load_candidate_embeddings_cache(candidate_cache_path)
        else:
            print(f"Cached candidate embeddings not found; building from source={candidate_source}.")
            candidate_item_ids, candidate_embeddings = build_candidate_embeddings(
                helper=helper,
                model=model,
                candidate_path=candidate_path if candidate_source == "official_candidate" else None,
                device=runtime_device,
                candidate_source=candidate_source,
                batch_size=int(args.candidate_emb_batch_size),
                scanner_batch_size=int(args.candidate_scanner_batch_size),
                use_fp16=candidate_fp16,
            )
            _save_candidate_embeddings_cache(candidate_cache_path, candidate_item_ids, candidate_embeddings)
            print(f"Saved candidate embedding cache to {candidate_cache_path}")
    else:
        candidate_item_ids, candidate_embeddings = build_candidate_embeddings(
            helper=helper,
            model=model,
            candidate_path=candidate_path if candidate_source == "official_candidate" else None,
            device=runtime_device,
            candidate_source=candidate_source,
            batch_size=int(args.candidate_emb_batch_size),
            scanner_batch_size=int(args.candidate_scanner_batch_size),
            use_fp16=candidate_fp16,
        )
    effective_top_k = min(args.top_k, len(candidate_item_ids))
    if effective_top_k <= 0:
        raise ValueError("Candidate set is empty, cannot run retrieval.")

    query_embeddings, targets = _encode_user_embeddings(
        model=model,
        helper=helper,
        item_to_sid=item_to_sid,
        seq_path=args.seq_path,
        click_action=int(args.click_action),
        device=runtime_device,
        batch_size=args.encode_batch_size,
        scanner_batch_size=int(args.scanner_batch_size),
    )

    if args.retrieval_backend == "faiss":
        topk_indices = _retrieve_topk_with_faiss(
            candidate_embeddings=candidate_embeddings,
            query_embeddings=query_embeddings,
            top_k=effective_top_k,
            batch_size=args.score_batch_size,
            index_type=args.faiss_index_type,
            hnsw_m=args.faiss_hnsw_m,
            hnsw_ef_construction=args.faiss_ef_construction,
            hnsw_ef_search=args.faiss_ef_search,
        )
    else:
        topk_indices = _retrieve_topk_with_torch(
            candidate_embeddings=candidate_embeddings,
            query_embeddings=query_embeddings,
            top_k=effective_top_k,
            device=runtime_device,
            batch_size=args.score_batch_size,
        )

    predictions: list[list[int]] = []
    for row in topk_indices:
        row_prediction = [candidate_item_ids[index] for index in row if 0 <= index < len(candidate_item_ids)]
        if len(row_prediction) < effective_top_k:
            row_prediction.extend([0] * (effective_top_k - len(row_prediction)))
        predictions.append(row_prediction)

    report = evaluate_topk_predictions(predictions, targets, k=effective_top_k)
    dump_json(args.output_path, {"report": asdict(report)})


if __name__ == "__main__":
    main()
