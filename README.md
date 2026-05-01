# TAAC Generative Recommendation Project

## Summary

This project turns the official TAAC2025 baseline into a local-compute-friendly generative recommendation project.

The implementation has three main tracks:

1. Official baseline as a retrieval/discriminative control group
2. RQ-VAE semantic ID preprocessing on `TencentGR-1M`
3. A lightweight SID generator that predicts the next clicked item's semantic ID from user history

The primary experiment budget is a single 24 GB GPU. The main dataset/profile is:

- `TencentGR-1M`
- `mm_emb_81_32` only
- short sequence length
- FlashAttention / SDPA
- gradient checkpointing
- FP16 mixed precision

This project does not claim hidden-test leaderboard gains. All comparisons are made on a reproducible offline split built from the public data.

## Current Generative Design (v2)

The active generative pipeline now uses a TIGER-style tokenized sequence model:

- each behavior is tokenized as `ACTION + SID_1 + SID_2 + ... + [SEP]`
- user static features are fused into a dedicated user token at sequence start
- next-token training uses full user sequence with shift labels
- only SID tokens of click events are included in CE via loss mask
- default architecture is encoder-decoder (optional decoder-only mode)
- inference conditions on click action token, then autoregressively generates `SID_1 -> SID_2 -> ...`

## Repository Structure

```text
taac_gr_project/
├── README.md
├── requirements.txt
├── configs/
│   ├── data/
│   │   ├── debug_small.yaml
│   │   └── full_1m_light.yaml
│   ├── baseline/
│   │   └── sasrec_mm81.yaml
│   ├── rqvae/
│   │   └── rqvae_mm81_default.yaml
│   ├── rqkmeans/
│   │   ├── rqkmeans_encoder_decoder.yaml
│   │   └── rqkmeans_dense_event_decoder.yaml
│   ├── generative/
│   │   ├── sid_generator_encoder_decoder.yaml
│   │   └── sid_generator_dense_event_decoder.yaml
│   └── eval/
│       └── offline_last_click.yaml
├── data/
│   ├── raw/
│   │   └── TencentGR-1M/
│   ├── processed/
│   │   ├── splits/
│   │   ├── semantic_id/
│   │   ├── caches/
│   │   └── candidate_index/
│   └── artifacts/
│       ├── baseline/
│       └── generative/
├── scripts/
│   ├── build_offline_split.py
│   ├── train_baseline.py
│   ├── eval_baseline.py
│   ├── train_rqvae.py
│   ├── build_semantic_id.py
│   ├── train_sid_generator.py
│   ├── infer_sid_generator.py
│   └── eval_offline.py
├── src/
│   ├── data/
│   ├── baseline/
│   ├── semantic_id/
│   ├── generative/
│   ├── metrics/
│   └── utils/
├── outputs/
│   ├── logs/
│   ├── checkpoints/
│   ├── reports/
│   └── cases/
└── external/
    └── baseline_2025/
```

## Data

### Raw Data

The main raw data source is:

- `TAAC2025/TencentGR-1M`

Required raw components:

- `seq/`
- `item_feat/`
- `user_feat/`
- `candidate/`
- `indexer.pkl`
- `mm_emb/emb_81_32_parquet/`

### Why Only `mm_emb_81_32`

The full multimodal package is too heavy for a local single-GPU workflow. This project intentionally uses only:

- `mm_emb_81_32`

This keeps the semantic-ID pipeline practical while preserving a valid multimodal path.

## Baseline Control Group

### Source

Official baseline repository:

- `https://github.com/TencentAdvertisingAlgorithmCompetition/baseline_2025`

Official baseline uses:

- a self-built lightweight SASRec-style Transformer encoder
- manual feature fusion
- BCE training with negative sampling
- candidate embedding generation plus ANN retrieval

Important baseline files:

- `main.py`
- `dataset.py`
- `model.py`
- `infer.py`
- `eval.py`
- `model_rqvae.py`

### Baseline Adaptation Requirements

The baseline remains the control group and should not be conceptually rewritten.

Required adaptation:

- import the official repo under `external/baseline_2025/`
- add project-side wrappers instead of deeply rewriting baseline internals
- replace baseline-only validation loss reporting with a unified offline ranking evaluation

The baseline must be evaluated on the same split and candidate set as the generative model.

## Offline Evaluation Protocol

### Main Rule

The project uses a reproducible public-data offline protocol.

For each user:

- the last `click` event becomes the validation target
- all earlier events become the history context

Training uses earlier click targets from the same user as prefix-to-next-click samples.

### Main Metrics

- `Recall@10`
- `NDCG@10`
- `HitRate@10`

### Auxiliary Metrics

- token accuracy
- token cross-entropy
- semantic-ID recovery failure rate
- inference latency
- peak GPU memory

## Semantic ID Pipeline

### High-Level Idea

This project uses a semantic-ID generation route.

Pipeline:

1. item multimodal embedding (+ optional item feature embedding) -> RQ-VAE -> semantic item ID
2. user history -> lightweight sequence model -> next item semantic ID
3. predicted semantic ID -> SID bucket recovery -> top-K recommendation

### Important Clarification

RQ-VAE does not take raw `item_id` as input.

RQ-VAE input is the item's continuous embedding:

- default: `mm_emb_81_32`
- optional: concat with `item_feat` embedding (13-d), then pass an input MLP adapter

The item ID is only the index used to attach the learned semantic code back to each item.

## RQ-VAE

### Input

- item embedding from `mm_emb_81_32`
- shape per item: `[32]`

### Output

Each item is assigned a fixed-length semantic ID:

- `sid_1`
- `sid_2`
- `sid_3`
- optional disambiguation level `sid_4` in `{0,1,2,3}` to split crowded `(sid_1,sid_2,sid_3)` buckets

Default vocabulary:

- `sid_1 in [0, 127]`
- `sid_2 in [0, 127]`
- `sid_3 in [0, 127]`
- `sid_4 in [0, 3]` (when enabled)

### Default RQ-VAE Hyperparameters

- `input_dim = 32` (encoder latent input)
- `input_adapter_hidden_dim = 128`
- `hidden_channels = [64, 64]`
- `latent_dim = 32`
- `num_codebooks = 3`
- `codebook_size = [128, 128, 128]`
- `shared_codebook = false`
- `kmeans_method = "kmeans"`
- `kmeans_iters = 25`
- `distances_method = "l2"`
- `loss_beta = 0.25`
- `batch_size = 4096`
- `epochs = 20`
- `lr = 1e-3`
- `use_item_features = true` (optional)
- `append_sid4 = true` (optional)
- `weight_decay = 1e-5`
- `grad_clip_norm = 5.0`
- `mixed_precision = true`
- `early_stop_patience = 3`
- `val_ratio = 0.02`
- `seed = 42`

### RQ-VAE Loss

The RQ-VAE stage uses:

- reconstruction loss
- residual quantization loss

Definitions:

- `L_recon = MSE(x_hat, x_gt)`
- `L_rq = sum_i(||sg(res_i) - q_i||^2 + beta * ||res_i - sg(q_i)||^2)`
- `L_rqvae = L_recon + L_rq`

No negative sampling is used in the RQ-VAE stage.

### RQ-VAE Artifacts

Expected outputs:

- `item_sid.parquet`
- `sid_to_items.json`
- `rqvae_ckpt.pt`
- `rqvae_report.json`

## SID Generator Model

### Model Family

The next-SID predictor is a lightweight SASRec-style causal Transformer.

It is not a decoder-only LLM and not a seq2seq model.

This choice keeps:

- fair comparability with the official baseline
- local training cost under control
- implementation complexity manageable

### Transformer Implementation Requirements

The implementation must explicitly use:

- PyTorch `scaled_dot_product_attention` when available
- FlashAttention/SDPA backend
- gradient checkpointing
- FP16 mixed precision

Fallback to regular masked attention is allowed only when SDPA is unavailable.

The implementation should not pull a heavyweight external pretrained Transformer.

### Semantic Prediction Mode

`sid_1` and `sid_2` are predicted in parallel.

Default mode:

- one classification head for `sid_1`
- one classification head for `sid_2`

This project does not use autoregressive `sid_1 -> sid_2` decoding in v1.

### Default Model Hyperparameters

- `max_seq_len = 64`
- `hidden_size = 128`
- `num_layers = 2`
- `num_heads = 4`
- `ffn_hidden_size = 256`
- `dropout = 0.1`
- `attention_dropout = 0.1`
- `batch_size = 256`
- `lr = 1e-3`
- `weight_decay = 1e-5`
- `epochs = 10`
- `amp_dtype = fp16`
- `gradient_checkpointing = true`
- `use_flash_attention = true`

## Sample Construction

### Action Semantics

For `TencentGR-1M`:

- `0 = exposure`
- `1 = click`

Exposure means the item was shown. Click means the user actively interacted.

In this project:

- exposure is kept as context
- click is used as the prediction target

### Training Samples

For each user, training now uses one full sequence sample:

- input tokens = `[USER] + EVENT_1 + EVENT_2 + ... + EVENT_T`  
  where each event is `ACTION + SID_1 + SID_2 + ... + [SEP]`
- labels = shifted sequence (`input[1:]`)
- CE is computed on all positions and then masked to keep only clicked-item SID positions

Filtering rules:

- users with no valid semantic-ID events are dropped
- sequences are truncated to the most recent `max_seq_len` tokens (while preserving the leading user token)

### Validation Samples

For each user:

- keep only the last click as validation target
- use all earlier events as context

Each validation user contributes exactly one sample.

## DataLoader Definition

### Generative Dataset Output

Each sample should return:

- `sid_seq`
  - shape: `[L, 2]`
  - dtype: `torch.long`
- `action_seq`
  - shape: `[L]`
  - dtype: `torch.long`
- `item_feat_dict`
  - feature-wise tensors, each logically aligned to `[L]`
- `user_feat_dict`
  - sparse features as scalar ids
  - array features as padded vectors
- `seq_mask`
  - shape: `[L]`
  - dtype: `torch.bool`
- `target_sid_1`
  - scalar `torch.long`
- `target_sid_2`
  - scalar `torch.long`
- `target_item_id`
  - scalar `torch.long`
- `user_id`

### Batched Output

After collation:

- `sid_seq`: `[B, L, 2]`
- `action_seq`: `[B, L]`
- `seq_mask`: `[B, L]`
- `item_feat_dict`: each feature `[B, L]`
- `user_feat_dict`:
  - sparse features `[B]`
  - array features `[B, A]`
- `target_sid_1`: `[B]`
- `target_sid_2`: `[B]`
- `target_item_id`: `[B]`

### Padding Rules

- left padding
- sequence padding id = `0`
- feature padding id = `0`
- valid positions marked by `seq_mask`

## Model Input/Output Dimensions

### Inputs

Main sequential inputs:

- `item_sid_seq`: `[B, L, 2]`
- `action_type_seq`: `[B, L]`
- `padding_mask`: `[B, L]`

Feature inputs:

- `item_feat_dict`: feature-wise tensors aligned to `[B, L]`
- `user_feat_dict`: sparse `[B]`, array `[B, A]`

### Internal Embeddings

Recommended composition:

- `sid_1_emb`: `[B, L, H]`
- `sid_2_emb`: `[B, L, H]`
- `action_emb`: `[B, L, H]`
- `item_feat_emb`: `[B, L, H]`
- `user_feat_emb`: `[B, H]`, then broadcast over sequence

Combined input:

- `x = sid_1_emb + sid_2_emb + action_emb + item_feat_proj + user_feat_broadcast + pos_emb`
- shape: `[B, L, H]`

### Outputs

Encoder output:

- `[B, L, H]`

Final hidden state:

- `[B, H]`

Prediction heads:

- `sid_1_logits`: `[B, 256]`
- `sid_2_logits`: `[B, 256]`

## Losses

### Baseline Loss

The official baseline remains discriminative:

- `L_baseline = BCE(pos_logits, 1) + BCE(neg_logits, 0)`

This stage uses negative sampling.

### SID Generator Loss

The generative model uses shifted-sequence cross-entropy with click-SID masking:

- `L_token = CrossEntropy(logits_t, target_t)` for each position
- `L_gen = mean(L_token over masked positions)`
- masked positions correspond to SID tokens of click events only

### Optional Losses

These are not part of v1:

- item embedding alignment loss
- contrastive loss
- next-action auxiliary loss

## Candidate Recovery

### Recovery Rule

The model predicts SID tuples, then recovers items from SID buckets.

Recovery steps:

1. exact bucket match on full SID tuple
2. if empty, fall back to prefix buckets
3. if still insufficient, fill top-K by embedding similarity or popularity

Candidate restriction is now optional and disabled by default in the generative pipeline.

## Scripts

The project should provide the following entry points:

- `scripts/build_offline_split.py`
- `scripts/split_seq_parquet.py`
- `scripts/train_baseline.py`
- `scripts/eval_baseline.py`
- `scripts/train_rqvae.py`
- `scripts/build_semantic_id.py`
- `scripts/train_sid_generator.py`
- `scripts/infer_sid_generator.py`
- `scripts/eval_offline.py`

`build_offline_split.py` now supports `--output-format parquet|both` to generate
user-level `train.parquet` / `test.parquet` directly from raw `seq` for
train/eval consistency.

## Implementation Sequence

1. Import official baseline under `external/baseline_2025`
2. Add project-side baseline wrappers and offline evaluation adapter
3. Build the offline split from public `seq`
4. Train RQ-VAE and export semantic IDs
5. Build the SID generator dataset and model
6. Train/infer/evaluate the generative model on the same split

## Verification

Minimum verification after each major milestone:

- Python import smoke check
- config load smoke check
- split-building dry run on a tiny subset
- baseline evaluator smoke run
- RQ-VAE tiny overfit check
- SID generator tiny overfit check

Before considering the implementation ready:

- `ruff check .`
- `python -m compileall .`
- targeted smoke scripts for baseline and generative paths
