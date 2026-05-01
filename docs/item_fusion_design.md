# Item Fusion Embedding Design

## Goal

Build a stable `item_fusion_embedding` for semantic tokenization.

This embedding should:

- use `mm_emb` when available
- use `item_feat` when `mm_emb` is missing
- keep one unified dense space for downstream `RQ-VAE` / `RQ-KMeans`
- be precomputed and cached to avoid repeated IO during tokenizer training

## Scope Boundary

`item_fusion_embedding` is only for tokenizer input.

It is **not**:

- the sequence model input embedding
- the SID token embedding
- the final candidate retrieval embedding

The downstream flow remains:

1. `item_fusion_embedding -> tokenizer -> SID`
2. `SID sequence -> sequence model -> next SID`
3. `SID -> item candidates`

## Current Problems

The current semantic-id path has two limitations:

1. `load_rqvae_embeddings(...)` only consumes raw `mm_emb`.
2. `_load_item_feature_embeddings(...)` flattens item features into normalized scalar columns, which is too weak for sparse categorical item features.

In the baseline code, item features `100/101/102/112/114/115/116/117/118/119/120/121/122` are treated as sparse categorical features, not continuous values.

## Target Architecture

Add a separate `item_fusion` stage before tokenizer training.

### Inputs

- `mm_emb`: dense vector per item
- `item_feat`: sparse categorical item features
- `indexer["f"]`: feature vocab mapping for each item feature field

### Outputs

Precomputed parquet:

- `item_id: int64`
- `emb: list<float32>`
- `has_mm: bool`
- `has_item_feat: bool`
- `fusion_source: int8`

Recommended path:

- `data/processed/item_fusion/item_fusion_emb_<run_tag>.parquet`

## Model Design

### 1. MM Branch

Input:

- normalized `mm_emb`

Module:

- `LayerNorm(mm_dim)`
- `Linear(mm_dim, hidden_dim)`
- `GELU`
- `Linear(hidden_dim, fusion_dim)`

Output:

- `mm_proj: [N, fusion_dim]`

### 2. Item Feature Branch

Treat all current item features as sparse categorical fields.

Per field:

- map raw feature value through `indexer["f"][feature_id]`
- reserve `0` for missing / cold / unseen
- embed with `Embedding(vocab_size + 1, field_dim, padding_idx=0)`

Field aggregation:

- concatenate all field embeddings
- `LayerNorm`
- `Linear(total_field_dim, hidden_dim)`
- `GELU`
- `Linear(hidden_dim, fusion_dim)`

Output:

- `feat_proj: [N, fusion_dim]`

### 3. Missing-Modality Aware Fusion

Use a small gating network:

- input: `[mm_proj, feat_proj, has_mm, has_item_feat]`
- gate: `alpha = sigmoid(MLP(...))`

Fusion:

- if both branches exist:
  - `fused = mm_proj + alpha * feat_proj`
- if only `mm_emb` exists:
  - `fused = mm_proj`
- if only `item_feat` exists:
  - `fused = feat_proj`

Final normalization:

- `LayerNorm`
- `L2 normalize`

Output:

- `item_fusion_embedding: [N, fusion_dim]`

Recommended default:

- `fusion_dim = 256`
- `field_dim = 16`
- `hidden_dim = 512`

## Training Design

Train the fusion module separately before tokenizer training.

### Overlap Set

Use items that have both:

- valid `mm_emb`
- valid `item_feat`

### Main Objective

Use `mm_emb` as teacher signal for the feature branch and fused branch.

Loss:

- `feat_distill_cosine = 1 - cosine(feat_proj, stopgrad(mm_proj))`
- `feat_distill_mse = mse(feat_proj, stopgrad(mm_proj))`
- `fusion_recon_cosine = 1 - cosine(fused, stopgrad(mm_proj))`

Recommended total:

- `loss = 1.0 * fusion_recon_cosine + 0.5 * feat_distill_cosine + 0.1 * feat_distill_mse`

### Modality Dropout

During training, randomly drop one branch:

- drop `mm` with probability `p_mm_drop`
- drop `item_feat` with probability `p_feat_drop`

This is required so the feature branch can cover items without `mm_emb`.

Recommended defaults:

- `p_mm_drop = 0.3`
- `p_feat_drop = 0.1`

### Optional Later Extension

After the minimal version is stable, optionally add:

- co-occurrence InfoNCE from item sequences
- popularity / time features
- multiple `mm_emb` sources instead of one

## Pipeline Integration

### New Modules

- `src/item_fusion/model.py`
  - `ItemFeatureEncoder`
  - `ItemFusionEncoder`
- `src/item_fusion/dataset.py`
  - overlap item dataset
  - feature-id mapping logic
- `src/item_fusion/exporter.py`
  - write precomputed fused embeddings parquet
- `src/item_fusion/config.py`
  - parse fusion config

### New Scripts

- `scripts/train_item_fusion.py`
  - train fusion encoder
  - save checkpoint to `outputs/checkpoints/item_fusion_<run_tag>.pt`
- `scripts/build_item_fusion_embeddings.py`
  - export all item fusion embeddings
  - save parquet to `data/processed/item_fusion/item_fusion_emb_<run_tag>.parquet`
  - save logs to `outputs/logs/build_item_fusion_embeddings_<run_tag>.log`

### Existing Script Changes

`train_rqvae.py` and `build_semantic_id.py` should stop assuming raw `mm_emb` input only.

Replace the current semantic meaning:

- old: `load_rqvae_embeddings(mm_emb_path, indexer_path, ...)`
- new: `load_tokenizer_input_embeddings(...)`

Supported input types:

- raw `mm_emb`
- precomputed `item_fusion_embedding`

For the fusion path, tokenizer training should read the precomputed parquet directly and avoid rescanning raw `mm_emb` plus `item_feat`.

## IO Strategy

Do not build fusion embeddings on the fly during `train_rqvae.py`.

Use an offline cache:

1. scan raw `mm_emb` / `item_feat` once
2. build `item_fusion_emb_<run_tag>.parquet`
3. train tokenizer only from this parquet

This keeps:

- CPU path simple
- logs cleaner
- reruns much faster

## Semantic Cleanup Rules

To keep the code clear, enforce these boundaries:

### 1. Do not overload `semantic_id.embedding_loader`

Current file mixes:

- raw mm scanning
- item feature parsing
- tokenizer input preprocessing

After fusion support, this becomes too broad.

Split responsibilities:

- raw data readers
- fusion embedding readers
- tokenizer input loader

### 2. Keep `item_fusion` separate from `semantic_id`

`item_fusion` is upstream data representation learning.

`semantic_id` is downstream quantization.

Do not put fusion model classes into `src/semantic_id/`.

### 3. One artifact, one meaning

Use different names for:

- raw `mm_emb`
- learned `item_fusion_embedding`
- quantized `SID`

Do not call all of them "item embedding" in manifests or logs.

### 4. Do not duplicate path inference

`run.sh` should pass explicit paths for:

- item fusion checkpoint
- item fusion embedding parquet
- tokenizer checkpoint
- semantic-id outputs

Avoid hidden fallback path guessing inside scripts.

## Minimal Version To Build First

Implement only this first:

1. one `mm_emb` source
2. sparse categorical item feature branch
3. modality-dropout distillation training
4. offline export parquet
5. tokenizer reads exported fusion embeddings

Do not add sequence-model item feature inputs in the same change.

## Expected Benefit

Compared with raw `mm_emb`, this design should:

- reduce tokenizer OOV caused by missing `mm_emb`
- give tokenizer a denser and more stable item space
- lower harmful SID collision
- make cold-start fallback less dependent on a single `unknown_sid`
