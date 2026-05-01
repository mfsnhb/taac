from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


LOGGER = logging.getLogger(__name__)


def _run_kmeans(
    data: torch.Tensor,
    num_clusters: int,
    kmeans_iters: int,
) -> torch.Tensor:
    try:
        from sklearn.cluster import KMeans
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("scikit-learn is required for kmeans initialization") from exc

    km = KMeans(n_clusters=num_clusters, max_iter=kmeans_iters, n_init="auto", random_state=42)
    centers = km.fit(data.detach().cpu().numpy()).cluster_centers_
    return torch.from_numpy(centers).to(dtype=data.dtype)


class MLPEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_channels: list[int], latent_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for out_dim in hidden_channels:
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU()])
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, latent_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class MLPDecoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_channels: list[int], output_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = latent_dim
        for out_dim in hidden_channels:
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU()])
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.codebook = nn.Parameter(torch.empty(codebook_size, embedding_dim))
        nn.init.normal_(self.codebook, mean=0.0, std=0.02)
        self.initialized = False

    def initialize_(self, centers: torch.Tensor) -> None:
        if centers.shape != self.codebook.shape:
            raise ValueError(f"Expected centers with shape {tuple(self.codebook.shape)}, got {tuple(centers.shape)}")
        with torch.no_grad():
            self.codebook.copy_(centers.to(device=self.codebook.device, dtype=self.codebook.dtype))
        self.initialized = True

    def quantize(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distances = torch.cdist(x, self.codebook)
        indices = torch.argmin(distances, dim=-1)
        quantized = F.embedding(indices, self.codebook)
        return quantized, indices


@dataclass(slots=True)
class QuantizationOutput:
    quantized: torch.Tensor
    quantized_st: torch.Tensor
    semantic_ids: torch.Tensor
    rq_loss: torch.Tensor


@dataclass(slots=True)
class RqvaeForwardOutput:
    x_hat: torch.Tensor
    semantic_ids: torch.Tensor
    recon_loss: torch.Tensor
    rq_loss: torch.Tensor
    usage_entropy: torch.Tensor
    total_loss: torch.Tensor


class ResidualVectorQuantizer(nn.Module):
    def __init__(self, codebook_sizes: list[int], embedding_dim: int, beta: float) -> None:
        super().__init__()
        self.beta = beta
        self.codebooks = nn.ModuleList(VectorQuantizer(size, embedding_dim) for size in codebook_sizes)

    @torch.no_grad()
    def initialize_codebooks(
        self,
        latents: torch.Tensor,
        method: str,
        kmeans_iters: int,
        sample_size: int,
    ) -> None:
        if all(codebook.initialized for codebook in self.codebooks):
            return

        if sample_size > 0 and latents.shape[0] > sample_size:
            perm = torch.randperm(latents.shape[0], device=latents.device)[:sample_size]
            latents = latents[perm]

        residual = latents.detach().to(dtype=self.codebooks[0].codebook.dtype)
        for level, codebook in enumerate(self.codebooks, start=1):
            if method == "kmeans":
                centers = _run_kmeans(residual, codebook.codebook.shape[0], kmeans_iters)
            else:
                indices = torch.randperm(residual.shape[0], device=residual.device)[: codebook.codebook.shape[0]]
                centers = residual[indices].detach().cpu()
            codebook.initialize_(centers)
            quantized, _ = codebook.quantize(residual.to(codebook.codebook.device))
            residual = (residual.to(quantized.device) - quantized).detach()
            LOGGER.info("Initialized RQ codebook %d/%d with method=%s", level, len(self.codebooks), method)

    def forward(
        self,
        latents: torch.Tensor,
    ) -> QuantizationOutput:
        residual = latents
        quantized_sum = torch.zeros_like(latents)
        semantic_ids: list[torch.Tensor] = []
        rq_loss = latents.new_zeros(())

        for codebook in self.codebooks:
            quantized, indices = codebook.quantize(residual)
            semantic_ids.append(indices.unsqueeze(-1))
            rq_loss = rq_loss + F.mse_loss(quantized, residual.detach()) + self.beta * F.mse_loss(
                residual,
                quantized.detach(),
            )
            quantized_sum = quantized_sum + quantized
            residual = residual - quantized

        quantized_st = latents + (quantized_sum - latents).detach()
        return QuantizationOutput(
            quantized=quantized_sum,
            quantized_st=quantized_st,
            semantic_ids=torch.cat(semantic_ids, dim=-1),
            rq_loss=rq_loss,
        )


class RQVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        model_type: str,
        hidden_channels: list[int],
        decoder_hidden_channels: list[int] | None,
        latent_dim: int,
        num_codebooks: int,
        codebook_size: list[int],
        shared_codebook: bool,
        kmeans_method: str,
        kmeans_iters: int,
        distances_method: str,
        loss_beta: float,
        device: str,
        latent_l2_normalize: bool = False,
    ) -> None:
        super().__init__()
        if shared_codebook:
            raise NotImplementedError("shared_codebook=True is not supported in the local RQ-VAE implementation")
        if distances_method != "l2":
            raise NotImplementedError("Only l2 distance is supported in the local RQ-VAE implementation")
        if len(codebook_size) != num_codebooks:
            raise ValueError("num_codebooks and codebook_size length must match")

        self.input_dim = int(input_dim)
        if self.input_dim <= 0:
            raise ValueError(f"input_dim must be > 0, got {self.input_dim}")

        self.model_type = str(model_type).strip().lower()
        if self.model_type not in {"mlp", "identity"}:
            raise ValueError(
                f"Unsupported model_type={model_type!r}. Expected one of ['mlp', 'identity']."
            )
        self.device_name = device
        self.kmeans_method = str(kmeans_method).strip().lower()
        if self.kmeans_method not in {"kmeans", "random"}:
            raise ValueError(
                f"Unsupported kmeans_method={kmeans_method!r}. Expected one of ['kmeans', 'random']."
            )
        self.kmeans_iters = int(kmeans_iters)
        self.codebook_size = tuple(int(size) for size in codebook_size)
        self.latent_l2_normalize = bool(latent_l2_normalize)
        if self.model_type == "identity":
            self.latent_dim = self.input_dim
            self.encoder = nn.Identity()
            self.decoder = nn.Identity()
        else:
            self.latent_dim = int(latent_dim)
            encoder_hidden = [int(channel) for channel in hidden_channels]
            if not encoder_hidden:
                raise ValueError("model_type=mlp requires hidden_channels to be non-empty.")
            if decoder_hidden_channels is None:
                decoder_hidden = list(reversed(encoder_hidden))
            else:
                decoder_hidden = [int(channel) for channel in decoder_hidden_channels]
                if not decoder_hidden:
                    raise ValueError("decoder_hidden_channels must not be empty when provided.")
            self.encoder = MLPEncoder(self.input_dim, encoder_hidden, self.latent_dim)
            self.decoder = MLPDecoder(self.latent_dim, decoder_hidden, self.input_dim)
        self.quantizer = ResidualVectorQuantizer(codebook_size, self.latent_dim, loss_beta)
        self.to(device)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, quantized: torch.Tensor) -> torch.Tensor:
        return self.decoder(quantized)

    def _normalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        if not self.latent_l2_normalize:
            return latents
        return F.normalize(latents, p=2.0, dim=-1, eps=1e-12)

    @torch.no_grad()
    def initialize_codebooks(
        self,
        embeddings: torch.Tensor,
        sample_size: int = 50000,
        encode_batch_size: int = 16384,
    ) -> None:
        self.eval()
        latent_batches: list[torch.Tensor] = []
        for start in range(0, embeddings.shape[0], encode_batch_size):
            batch = embeddings[start : start + encode_batch_size].to(self.device, dtype=torch.float32)
            latents = self._normalize_latents(self.encode(batch))
            latent_batches.append(latents.detach().cpu())
        latents = torch.cat(latent_batches, dim=0)
        self.quantizer.initialize_codebooks(
            latents=latents,
            method=self.kmeans_method,
            kmeans_iters=self.kmeans_iters,
            sample_size=sample_size,
        )
        self.train()

    @torch.no_grad()
    def _get_codebook(self, x_gt: torch.Tensor) -> torch.Tensor:
        inputs = x_gt.to(self.device, dtype=torch.float32)
        latents = self._normalize_latents(self.encode(inputs))
        quantized = self.quantizer(latents)
        return quantized.semantic_ids

    @staticmethod
    def _entropy_from_probs(probs: torch.Tensor) -> torch.Tensor:
        if probs.numel() == 0:
            return probs.new_zeros(())
        safe_probs = probs.clamp(min=1e-8)
        return -(safe_probs * torch.log(safe_probs)).sum()

    def _compute_usage_entropy(
        self,
        semantic_ids: torch.Tensor,
    ) -> torch.Tensor:
        if semantic_ids.ndim != 2 or semantic_ids.shape[0] <= 1:
            return semantic_ids.new_zeros((), dtype=torch.float32)
        _, joint_counts = torch.unique(semantic_ids, dim=0, return_counts=True)
        joint_probs = joint_counts.to(dtype=torch.float32) / float(semantic_ids.shape[0])
        return self._entropy_from_probs(joint_probs)

    def compute_loss(
        self,
        x_hat: torch.Tensor,
        x_gt: torch.Tensor,
        semantic_ids: torch.Tensor,
        rq_loss: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        recon_loss = F.mse_loss(x_hat, x_gt, reduction="mean")
        usage_entropy = self._compute_usage_entropy(semantic_ids=semantic_ids)
        total_loss = recon_loss + rq_loss
        return (
            recon_loss,
            rq_loss,
            usage_entropy,
            total_loss,
        )

    def forward(self, x_gt: torch.Tensor) -> RqvaeForwardOutput:
        x_gt = x_gt.to(self.device, dtype=torch.float32)
        latents = self._normalize_latents(self.encode(x_gt))
        quantized = self.quantizer(latents)
        decode_input = quantized.quantized if self.model_type == "identity" else quantized.quantized_st
        x_hat = self.decode(decode_input)
        (
            recon_loss,
            rq_loss,
            usage_entropy,
            total_loss,
        ) = self.compute_loss(
            x_hat=x_hat,
            x_gt=x_gt,
            semantic_ids=quantized.semantic_ids,
            rq_loss=quantized.rq_loss,
        )
        return RqvaeForwardOutput(
            x_hat=x_hat,
            semantic_ids=quantized.semantic_ids,
            recon_loss=recon_loss,
            rq_loss=rq_loss,
            usage_entropy=usage_entropy,
            total_loss=total_loss,
        )
