from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

from _bootstrap import bootstrap

bootstrap()

from src.semantic_id.embedding_loader import load_precomputed_tokenizer_embeddings, load_tokenizer_embeddings
from src.semantic_id.script_utils import resolve_input_l2_normalize, write_run_manifest
from src.semantic_id.trainer import build_rqvae, fit_rqvae, rqvae_config_from_dict
from src.utils.config import load_yaml
from src.utils.io import dump_json
from src.utils.logging import setup_logging


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _derive_checkpoint_variant_path(output_path: Path, variant_name: str) -> Path:
    stem = output_path.stem
    prefix = "rqvae_ckpt_"
    if stem.startswith(prefix):
        run_tag = stem[len(prefix) :]
        return output_path.with_name(f"rqvae_{variant_name}_{run_tag}{output_path.suffix}")
    return output_path.with_name(f"{stem}_{variant_name}{output_path.suffix}")


def _write_checkpoint_bundle(
    checkpoint_path: Path,
    *,
    state_dict: dict[str, torch.Tensor],
    metadata: dict[str, object],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state_dict = {
        key: value.detach().cpu().clone()
        for key, value in state_dict.items()
    }
    torch.save(cpu_state_dict, checkpoint_path)
    dump_json(checkpoint_path.with_suffix(".meta.json"), metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mm-emb-path", default=None, help="Path to mm_emb parquet folder.")
    parser.add_argument("--indexer-path", default=None, help="Path to indexer.pkl.")
    parser.add_argument("--embedding-path", default=None, help="Path to precomputed tokenizer input embedding parquet.")
    parser.add_argument("--embedding-source", default=None, help="Logical name for embedding_path source.")
    parser.add_argument("--mm-emb-batch-size", type=int, default=None)
    parser.add_argument("--mm-scan-log-every", type=int, default=None)
    parser.add_argument("--config", default=Path(__file__).resolve().parents[1] / "configs" / "rqvae" / "rqvae_mm81_default.yaml")
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)
    config_dict = load_yaml(args.config)
    input_l2_normalize = resolve_input_l2_normalize(config_dict)

    output_path = _resolve_path(args.output_path)
    config_path = _resolve_path(args.config)
    embedding_path = _resolve_path(args.embedding_path) if args.embedding_path else None
    mm_emb_path = _resolve_path(args.mm_emb_path) if args.mm_emb_path else None
    indexer_path = _resolve_path(args.indexer_path) if args.indexer_path else None
    if embedding_path is not None:
        embedding_source = str(args.embedding_source or "precomputed_parquet")
        logger.info("Loading precomputed embeddings: embedding_path=%s source=%s", embedding_path, embedding_source)
        bundle = load_precomputed_tokenizer_embeddings(embedding_path)
    else:
        if mm_emb_path is None or indexer_path is None:
            raise ValueError("Either --embedding-path or both --mm-emb-path and --indexer-path must be provided.")
        embedding_source = "mm_emb_parquet"
        logger.info(
            "Loading embeddings from parquet: mm_emb_path=%s indexer_path=%s",
            mm_emb_path,
            indexer_path,
        )
        mm_emb_batch_size = int(
            args.mm_emb_batch_size
            if args.mm_emb_batch_size is not None
            else config_dict.get("mm_emb_batch_size", 200000)
        )
        mm_scan_log_every = int(
            args.mm_scan_log_every
            if args.mm_scan_log_every is not None
            else config_dict.get("mm_scan_log_every", 20)
        )
        bundle = load_tokenizer_embeddings(
            mm_emb_path=mm_emb_path,
            indexer_path=indexer_path,
            mm_emb_batch_size=mm_emb_batch_size,
            mm_scan_log_every=mm_scan_log_every,
            l2_normalize=input_l2_normalize,
        )
    embeddings = bundle.embeddings
    logger.info(
        "RQ-VAE input embeddings loaded: source=%s items=%d dim=%d",
        embedding_source,
        len(bundle.item_ids),
        int(embeddings.shape[1]),
    )

    config = rqvae_config_from_dict(
        config_dict=config_dict,
        input_dim=int(embeddings.shape[1]),
    )
    manifest_path = output_path.with_suffix(".manifest.json")
    metadata_path = output_path.with_suffix(".meta.json")
    manifest = {
        "script": "train_rqvae.py",
        "argv": sys.argv,
        "config_path": str(config_path),
        "resolved_config": config_dict,
        "paths": {
            "mm_emb_path": None if mm_emb_path is None else str(mm_emb_path),
            "indexer_path": None if indexer_path is None else str(indexer_path),
            "embedding_path": None if embedding_path is None else str(embedding_path),
            "output_path": str(output_path),
            "metadata_path": str(metadata_path),
            "manifest_path": str(manifest_path),
        },
        "embedding": {
            "source": embedding_source,
            "item_count": int(embeddings.shape[0]),
            "input_dim": int(embeddings.shape[1]),
            "preprocessing": bundle.metadata,
            "input_l2_normalize": bool(input_l2_normalize) if embedding_path is None else None,
        },
        "rqvae": {
            "model_type": str(config.model_type),
            "latent_dim": int(config.latent_dim),
            "num_codebooks": int(config.num_codebooks),
            "codebook_size": list(config.codebook_size),
            "latent_l2_normalize": bool(config.latent_l2_normalize),
            "loss_beta": float(config.loss_beta),
            "batch_size": int(config.batch_size),
            "epochs": int(config.epochs),
            "lr": float(config.lr),
            "training_objective": "recon_loss_plus_rq_loss",
        },
    }
    write_run_manifest(logger=logger, path=manifest_path, manifest=manifest)
    logger.info(
        (
            "RQ-VAE config: model_type=%s input_dim=%d latent_dim=%d num_codebooks=%d "
            "codebook_size=%s kmeans_method=%s input_l2_normalize=%s latent_l2_normalize=%s "
            "loss_beta=%.6f batch_size=%d epochs=%d lr=%.6f"
        ),
        str(config.model_type),
        int(config.input_dim),
        int(config.latent_dim),
        int(config.num_codebooks),
        list(config.codebook_size),
        str(config.kmeans_method),
        bool(input_l2_normalize) if embedding_path is None else None,
        bool(config.latent_l2_normalize),
        float(config.loss_beta),
        int(config.batch_size),
        int(config.epochs),
        float(config.lr),
    )

    model = build_rqvae(config)
    fit_result = fit_rqvae(model, embeddings, config)
    best_loss_path = _derive_checkpoint_variant_path(output_path, "best_loss")
    best_collision_path = _derive_checkpoint_variant_path(output_path, "best_collision")

    metadata = {
        "embedding_source": embedding_source,
        "item_count": int(embeddings.shape[0]),
        "model_type": str(model.model_type),
        "input_dim": int(model.input_dim),
        "latent_dim": int(model.latent_dim),
        "codebook_size": list(model.codebook_size),
        "best_loss_epoch": int(fit_result.best_loss_epoch),
        "best_loss": float(fit_result.best_loss),
        "best_collision_epoch": int(fit_result.best_collision_epoch),
        "best_collision": None if fit_result.best_collision is None else float(fit_result.best_collision),
        "primary_checkpoint_role": "best_collision" if fit_result.best_collision_state_dict is not None else "current_model",
        "best_loss_checkpoint_path": str(best_loss_path),
        "best_collision_checkpoint_path": str(best_collision_path),
    }
    metadata["embedding_stats"] = bundle.metadata
    primary_state_dict = (
        fit_result.best_collision_state_dict
        if fit_result.best_collision_state_dict is not None
        else fit_result.model.state_dict()
    )
    _write_checkpoint_bundle(
        output_path,
        state_dict=primary_state_dict,
        metadata=metadata,
    )
    if fit_result.best_loss_state_dict is not None:
        _write_checkpoint_bundle(
            best_loss_path,
            state_dict=fit_result.best_loss_state_dict,
            metadata={**metadata, "checkpoint_role": "best_loss"},
        )
    if fit_result.best_collision_state_dict is not None:
        _write_checkpoint_bundle(
            best_collision_path,
            state_dict=fit_result.best_collision_state_dict,
            metadata={**metadata, "checkpoint_role": "best_collision"},
        )
    logger.info("RQ-VAE primary checkpoint saved: %s", output_path)
    logger.info("RQ-VAE best-loss checkpoint saved: %s", best_loss_path)
    logger.info("RQ-VAE best-collision checkpoint saved: %s", best_collision_path)
    logger.info("RQ-VAE metadata saved: %s", metadata_path)
    logger.info("RQ-VAE manifest saved: %s", manifest_path)


if __name__ == "__main__":
    main()
