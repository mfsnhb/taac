#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

usage() {
  cat <<'EOF'
Usage: bash scripts/run.sh [options]

Options:
  --run-tag TAG
  --config PATH
  --train-seq-path PATH
  --valid-seq-path PATH
  --eval-seq-path PATH
  --raw-seq-path PATH
  --item-feat-path PATH
  --indexer-path PATH
  --user-feat-path PATH
  --mm81-emb-path PATH
  --mm82-emb-path PATH
  --tokenizer-tower-ckpt-path PATH
  --tokenizer-emb-path PATH
  --rqkmeans-config PATH
  --rqkmeans-ckpt-path PATH
  --item-sid-path PATH
  --sid-to-items-path PATH
  --semantic-report-path PATH
  --checkpoint-path PATH
  --resume-checkpoint PATH
  --predictions-path PATH
  --eval-report-path PATH
  --num-workers N
  --click-action N
  --top-k N
  --beam-size N
  --item-context-cache-path PATH
  --item-hotness-bucket-count N
  --item-context-feature-dim N
  --disable-item-context-features
  --help
EOF
}

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  for candidate in python python3 /root/miniconda3/bin/python /opt/conda/bin/python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON_BIN="$(command -v "$candidate")"
      break
    fi
    if [[ -x "$candidate" ]]; then
      PYTHON_BIN="$candidate"
      break
    fi
  done
fi
if [[ -z "$PYTHON_BIN" ]]; then
  echo "[ERROR] No python executable found. Set PYTHON_BIN explicitly." >&2
  exit 1
fi

RUN_TAG="${RUN_TAG:-gen_$(date +%Y%m%d_%H%M%S)}"
CONFIG="${CONFIG:-$PROJECT_ROOT/configs/generative/sid_generator_gst.yaml}"
RQKMEANS_CONFIG="${RQKMEANS_CONFIG:-$PROJECT_ROOT/configs/rqkmeans/rqkmeans_gst.yaml}"

TRAIN_SEQ_PATH="${TRAIN_SEQ_PATH:-$PROJECT_ROOT/data/processed/splits/train.parquet}"
VALID_SEQ_PATH="${VALID_SEQ_PATH:-$PROJECT_ROOT/data/processed/splits/valid.parquet}"
EVAL_SEQ_PATH="${EVAL_SEQ_PATH:-$PROJECT_ROOT/data/processed/splits/test.parquet}"
RAW_SEQ_PATH="${RAW_SEQ_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/seq}"
ITEM_FEAT_PATH="${ITEM_FEAT_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/item_feat}"
INDEXER_PATH="${INDEXER_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/indexer.pkl}"
USER_FEAT_PATH="${USER_FEAT_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/user_feat}"
MM81_EMB_PATH="${MM81_EMB_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/mm_emb/emb_81_32_parquet}"
MM82_EMB_PATH="${MM82_EMB_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/mm_emb/emb_82_1024_parquet}"
RETRIEVAL_USE_MM82="${RETRIEVAL_USE_MM82:-0}"

SPLIT_IF_MISSING="${SPLIT_IF_MISSING:-1}"
SPLIT_BATCH_SIZE="${SPLIT_BATCH_SIZE:-100000}"
TOKENIZER_TOWER_IF_MISSING="${TOKENIZER_TOWER_IF_MISSING:-1}"
TOKENIZER_EMB_IF_MISSING="${TOKENIZER_EMB_IF_MISSING:-1}"
SEMANTIC_IF_MISSING="${SEMANTIC_IF_MISSING:-1}"

ARTIFACT_DIR="${ARTIFACT_DIR:-$PROJECT_ROOT/data/processed}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$PROJECT_ROOT/outputs/checkpoints}"
REPORT_DIR="${REPORT_DIR:-$PROJECT_ROOT/outputs/reports}"
LOG_ROOT="${LOG_ROOT:-$PROJECT_ROOT/outputs/logs}"

TOKENIZER_TOWER_CKPT_PATH="${TOKENIZER_TOWER_CKPT_PATH:-}"
TOKENIZER_EMB_PATH="${TOKENIZER_EMB_PATH:-}"
RQKMEANS_CKPT_PATH="${RQKMEANS_CKPT_PATH:-}"
ITEM_SID_PATH="${ITEM_SID_PATH:-}"
SID_TO_ITEMS_PATH="${SID_TO_ITEMS_PATH:-}"
SEMANTIC_REPORT_PATH="${SEMANTIC_REPORT_PATH:-}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"
PREDICTIONS_PATH="${PREDICTIONS_PATH:-}"
EVAL_REPORT_PATH="${EVAL_REPORT_PATH:-}"

NUM_WORKERS="${NUM_WORKERS:-2}"
CLICK_ACTION="${CLICK_ACTION:-1}"
TOP_K="${TOP_K:-30}"
BEAM_SIZE="${BEAM_SIZE:-20}"
ITEM_CONTEXT_CACHE_PATH="${ITEM_CONTEXT_CACHE_PATH:-$ARTIFACT_DIR/generative/item_context_features.pt}"
ITEM_HOTNESS_BUCKET_COUNT="${ITEM_HOTNESS_BUCKET_COUNT:-32}"
ITEM_CONTEXT_FEATURE_DIM="${ITEM_CONTEXT_FEATURE_DIM:-32}"
ITEM_CONTEXT_FEATURES_ENABLED="${ITEM_CONTEXT_FEATURES_ENABLED:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-tag) RUN_TAG="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --train-seq-path) TRAIN_SEQ_PATH="$2"; shift 2 ;;
    --valid-seq-path) VALID_SEQ_PATH="$2"; shift 2 ;;
    --eval-seq-path) EVAL_SEQ_PATH="$2"; shift 2 ;;
    --raw-seq-path) RAW_SEQ_PATH="$2"; shift 2 ;;
    --item-feat-path) ITEM_FEAT_PATH="$2"; shift 2 ;;
    --indexer-path) INDEXER_PATH="$2"; shift 2 ;;
    --user-feat-path) USER_FEAT_PATH="$2"; shift 2 ;;
    --mm81-emb-path) MM81_EMB_PATH="$2"; shift 2 ;;
    --mm82-emb-path) MM82_EMB_PATH="$2"; RETRIEVAL_USE_MM82=1; shift 2 ;;
    --tokenizer-tower-ckpt-path) TOKENIZER_TOWER_CKPT_PATH="$2"; shift 2 ;;
    --tokenizer-emb-path) TOKENIZER_EMB_PATH="$2"; shift 2 ;;
    --rqkmeans-config) RQKMEANS_CONFIG="$2"; shift 2 ;;
    --rqkmeans-ckpt-path) RQKMEANS_CKPT_PATH="$2"; shift 2 ;;
    --item-sid-path) ITEM_SID_PATH="$2"; shift 2 ;;
    --sid-to-items-path) SID_TO_ITEMS_PATH="$2"; shift 2 ;;
    --semantic-report-path) SEMANTIC_REPORT_PATH="$2"; shift 2 ;;
    --checkpoint-path) CHECKPOINT_PATH="$2"; shift 2 ;;
    --resume-checkpoint) RESUME_CHECKPOINT="$2"; shift 2 ;;
    --predictions-path) PREDICTIONS_PATH="$2"; shift 2 ;;
    --eval-report-path) EVAL_REPORT_PATH="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --click-action) CLICK_ACTION="$2"; shift 2 ;;
    --top-k) TOP_K="$2"; shift 2 ;;
    --beam-size) BEAM_SIZE="$2"; shift 2 ;;
    --item-context-cache-path) ITEM_CONTEXT_CACHE_PATH="$2"; shift 2 ;;
    --item-hotness-bucket-count) ITEM_HOTNESS_BUCKET_COUNT="$2"; shift 2 ;;
    --item-context-feature-dim) ITEM_CONTEXT_FEATURE_DIM="$2"; shift 2 ;;
    --disable-item-context-features) ITEM_CONTEXT_FEATURES_ENABLED=0; shift ;;
    --help|-h) usage; exit 0 ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

TOKENIZER_TOWER_CKPT_PATH="${TOKENIZER_TOWER_CKPT_PATH:-$CHECKPOINT_DIR/tokenizer_item_tower.pt}"
TOKENIZER_EMB_PATH="${TOKENIZER_EMB_PATH:-$ARTIFACT_DIR/tokenizer_item_tower/tokenizer_embedding.parquet}"
RQKMEANS_CKPT_PATH="${RQKMEANS_CKPT_PATH:-$CHECKPOINT_DIR/rqkmeans.npz}"
ITEM_SID_PATH="${ITEM_SID_PATH:-$ARTIFACT_DIR/semantic_id/item_sid.parquet}"
SID_TO_ITEMS_PATH="${SID_TO_ITEMS_PATH:-$ARTIFACT_DIR/semantic_id/sid_to_items.json}"
SEMANTIC_REPORT_PATH="${SEMANTIC_REPORT_PATH:-$ARTIFACT_DIR/semantic_id/semantic_id_report.json}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-$CHECKPOINT_DIR/gst_${RUN_TAG}.pt}"
PREDICTIONS_PATH="${PREDICTIONS_PATH:-$REPORT_DIR/predictions_${RUN_TAG}.json}"
EVAL_REPORT_PATH="${EVAL_REPORT_PATH:-$REPORT_DIR/offline_eval_${RUN_TAG}.json}"

mkdir -p \
  "$(dirname "$TRAIN_SEQ_PATH")" \
  "$(dirname "$TOKENIZER_TOWER_CKPT_PATH")" \
  "$(dirname "$TOKENIZER_EMB_PATH")" \
  "$(dirname "$RQKMEANS_CKPT_PATH")" \
  "$(dirname "$ITEM_SID_PATH")" \
  "$(dirname "$SID_TO_ITEMS_PATH")" \
  "$(dirname "$SEMANTIC_REPORT_PATH")" \
  "$(dirname "$CHECKPOINT_PATH")" \
  "$(dirname "$PREDICTIONS_PATH")" \
  "$(dirname "$EVAL_REPORT_PATH")" \
  "$(dirname "$ITEM_CONTEXT_CACHE_PATH")" \
  "$LOG_ROOT"

SPLIT_LOG_PATH="$LOG_ROOT/split_${RUN_TAG}.log"
TOKENIZER_TOWER_LOG_PATH="$LOG_ROOT/train_tokenizer_item_tower_${RUN_TAG}.log"
EXPORT_TOKENIZER_LOG_PATH="$LOG_ROOT/export_tokenizer_item_tower_${RUN_TAG}.log"
TRAIN_RQKMEANS_LOG_PATH="$LOG_ROOT/train_rqkmeans_${RUN_TAG}.log"
TRAIN_LOG_PATH="$LOG_ROOT/train_gst_${RUN_TAG}.log"
INFER_LOG_PATH="$LOG_ROOT/infer_gst_${RUN_TAG}.log"

for path in "$CONFIG" "$RQKMEANS_CONFIG" "$ITEM_FEAT_PATH" "$INDEXER_PATH" "$MM81_EMB_PATH"; do
  if [[ ! -e "$path" ]]; then
    echo "[ERROR] Missing required path: $path" >&2
    exit 1
  fi
done

if [[ ! -e "$TRAIN_SEQ_PATH" || ! -e "$VALID_SEQ_PATH" || ! -e "$EVAL_SEQ_PATH" ]]; then
  if [[ "$SPLIT_IF_MISSING" != "1" ]]; then
    echo "[ERROR] Missing split parquet and SPLIT_IF_MISSING=0" >&2
    exit 1
  fi
  if [[ ! -e "$RAW_SEQ_PATH" ]]; then
    echo "[ERROR] Missing RAW_SEQ_PATH for split generation: $RAW_SEQ_PATH" >&2
    exit 1
  fi
  echo "[INFO] Split parquet not found. Building train/valid/test split from raw seq..."
  "$PYTHON_BIN" scripts/build_seq_split.py \
    --seq-path "$RAW_SEQ_PATH" \
    --output-dir "$(dirname "$TRAIN_SEQ_PATH")" \
    --batch-size "$SPLIT_BATCH_SIZE" \
    --train-name "$(basename "$TRAIN_SEQ_PATH")" \
    --valid-name "$(basename "$VALID_SEQ_PATH")" \
    --test-name "$(basename "$EVAL_SEQ_PATH")" 2>&1 | tee "$SPLIT_LOG_PATH"
fi

common_item_args=(
  --item-feat-path "$ITEM_FEAT_PATH"
  --indexer-path "$INDEXER_PATH"
  --mm81-emb-path "$MM81_EMB_PATH"
)
if [[ "$RETRIEVAL_USE_MM82" == "1" ]]; then
  common_item_args+=(--mm82-emb-path "$MM82_EMB_PATH")
fi

if [[ ! -e "$TOKENIZER_TOWER_CKPT_PATH" ]]; then
  if [[ "$TOKENIZER_TOWER_IF_MISSING" != "1" ]]; then
    echo "[ERROR] Missing tokenizer tower checkpoint and TOKENIZER_TOWER_IF_MISSING=0: $TOKENIZER_TOWER_CKPT_PATH" >&2
    exit 1
  fi
  echo "[INFO] Training tokenizer item tower..."
  train_tokenizer_tower_cmd=(
    "$PYTHON_BIN" scripts/train_tokenizer_item_tower.py
    --seq-path "$TRAIN_SEQ_PATH"
    --config "$CONFIG"
    --output-path "$TOKENIZER_TOWER_CKPT_PATH"
    --click-action "$CLICK_ACTION"
    --num-workers "$NUM_WORKERS"
    "${common_item_args[@]}"
  )
  if [[ -e "$USER_FEAT_PATH" ]]; then
    train_tokenizer_tower_cmd+=(--user-feat-path "$USER_FEAT_PATH")
  fi
  "${train_tokenizer_tower_cmd[@]}" 2>&1 | tee "$TOKENIZER_TOWER_LOG_PATH"
fi

if [[ ! -e "$TOKENIZER_EMB_PATH" ]]; then
  if [[ "$TOKENIZER_EMB_IF_MISSING" != "1" ]]; then
    echo "[ERROR] Missing tokenizer embedding and TOKENIZER_EMB_IF_MISSING=0: $TOKENIZER_EMB_PATH" >&2
    exit 1
  fi
  echo "[INFO] Exporting tokenizer item embeddings for SID construction..."
  "$PYTHON_BIN" scripts/export_tokenizer_item_tower_embeddings.py \
    --config "$CONFIG" \
    --checkpoint "$TOKENIZER_TOWER_CKPT_PATH" \
    --output-path "$TOKENIZER_EMB_PATH" \
    "${common_item_args[@]}" 2>&1 | tee "$EXPORT_TOKENIZER_LOG_PATH"
fi

if [[ ! -e "$ITEM_SID_PATH" ]]; then
  if [[ "$SEMANTIC_IF_MISSING" != "1" ]]; then
    echo "[ERROR] Missing item SID artifact and SEMANTIC_IF_MISSING=0: $ITEM_SID_PATH" >&2
    exit 1
  fi
  echo "[INFO] Building SID with RQ-KMeans from tokenizer item embeddings..."
  "$PYTHON_BIN" scripts/train_rqkmeans.py \
    --project-root "$PROJECT_ROOT" \
    --config "$RQKMEANS_CONFIG" \
    --embedding-path "$TOKENIZER_EMB_PATH" \
    --embedding-source tokenizer_item_embedding \
    --indexer-path "$INDEXER_PATH" \
    --output-path "$RQKMEANS_CKPT_PATH" \
    --item-sid-path "$ITEM_SID_PATH" \
    --sid-to-items-path "$SID_TO_ITEMS_PATH" \
    --report-path "$SEMANTIC_REPORT_PATH" 2>&1 | tee "$TRAIN_RQKMEANS_LOG_PATH"
elif [[ ! -e "$SID_TO_ITEMS_PATH" ]]; then
  echo "[WARN] Missing sid-to-items artifact; training can proceed, but inference requires it: $SID_TO_ITEMS_PATH" >&2
fi

echo "[INFO] RUN_TAG=$RUN_TAG"
echo "[INFO] CONFIG=$CONFIG"
echo "[INFO] TRAIN_SEQ_PATH=$TRAIN_SEQ_PATH"
echo "[INFO] VALID_SEQ_PATH=$VALID_SEQ_PATH"
echo "[INFO] EVAL_SEQ_PATH=$EVAL_SEQ_PATH"
echo "[INFO] TOKENIZER_TOWER_CKPT_PATH=$TOKENIZER_TOWER_CKPT_PATH"
echo "[INFO] TOKENIZER_EMB_PATH=$TOKENIZER_EMB_PATH"
echo "[INFO] ITEM_SID_PATH=$ITEM_SID_PATH"
echo "[INFO] SID_TO_ITEMS_PATH=$SID_TO_ITEMS_PATH"
echo "[INFO] SEMANTIC_REPORT_PATH=$SEMANTIC_REPORT_PATH"
echo "[INFO] CHECKPOINT_PATH=$CHECKPOINT_PATH"
echo "[INFO] PREDICTIONS_PATH=$PREDICTIONS_PATH"
echo "[INFO] EVAL_REPORT_PATH=$EVAL_REPORT_PATH"
echo "[INFO] ITEM_CONTEXT_CACHE_PATH=$ITEM_CONTEXT_CACHE_PATH"

train_cmd=(
  "$PYTHON_BIN" scripts/train_gst.py
  --seq-path "$TRAIN_SEQ_PATH"
  --valid-target-path "$VALID_SEQ_PATH"
  --item-sid-path "$ITEM_SID_PATH"
  --sid-to-items-path "$SID_TO_ITEMS_PATH"
  --config "$CONFIG"
  --output-path "$CHECKPOINT_PATH"
  --click-action "$CLICK_ACTION"
  --item-context-cache-path "$ITEM_CONTEXT_CACHE_PATH"
  --item-hotness-bucket-count "$ITEM_HOTNESS_BUCKET_COUNT"
  --item-context-feature-dim "$ITEM_CONTEXT_FEATURE_DIM"
  --num-workers "$NUM_WORKERS"
  "${common_item_args[@]}"
)
if [[ "$ITEM_CONTEXT_FEATURES_ENABLED" != "1" ]]; then
  train_cmd+=(--disable-item-context-features)
fi
if [[ -n "$RESUME_CHECKPOINT" ]]; then
  train_cmd+=(--resume-checkpoint "$RESUME_CHECKPOINT")
fi
if [[ -e "$USER_FEAT_PATH" ]]; then
  train_cmd+=(--user-feat-path "$USER_FEAT_PATH")
fi

echo "[INFO] Starting decoder-only generative training..."
"${train_cmd[@]}" 2>&1 | tee "$TRAIN_LOG_PATH"

infer_cmd=(
  "$PYTHON_BIN" scripts/infer_gst.py
  --seq-path "$TRAIN_SEQ_PATH" "$VALID_SEQ_PATH"
  --target-path "$EVAL_SEQ_PATH"
  --item-sid-path "$ITEM_SID_PATH"
  --sid-to-items-path "$SID_TO_ITEMS_PATH"
  --checkpoint "$CHECKPOINT_PATH"
  --config "$CONFIG"
  --predictions-path "$PREDICTIONS_PATH"
  --eval-report-path "$EVAL_REPORT_PATH"
  --top-k "$TOP_K"
  --beam-size "$BEAM_SIZE"
  --item-context-cache-path "$ITEM_CONTEXT_CACHE_PATH"
  --item-hotness-bucket-count "$ITEM_HOTNESS_BUCKET_COUNT"
  --item-context-feature-dim "$ITEM_CONTEXT_FEATURE_DIM"
  --num-workers "$NUM_WORKERS"
  "${common_item_args[@]}"
)
if [[ "$ITEM_CONTEXT_FEATURES_ENABLED" != "1" ]]; then
  infer_cmd+=(--disable-item-context-features)
fi
if [[ -e "$USER_FEAT_PATH" ]]; then
  infer_cmd+=(--user-feat-path "$USER_FEAT_PATH")
fi

if [[ ! -e "$SID_TO_ITEMS_PATH" ]]; then
  echo "[ERROR] Missing sid-to-items artifact required for inference: $SID_TO_ITEMS_PATH" >&2
  exit 1
fi

echo "[INFO] Starting inference..."
"${infer_cmd[@]}" 2>&1 | tee "$INFER_LOG_PATH"

echo "[INFO] Done."
echo "[INFO] tokenizer_tower_ckpt=$TOKENIZER_TOWER_CKPT_PATH"
echo "[INFO] tokenizer_embedding=$TOKENIZER_EMB_PATH"
echo "[INFO] rqkmeans_ckpt=$RQKMEANS_CKPT_PATH"
echo "[INFO] item_sid=$ITEM_SID_PATH"
echo "[INFO] sid_to_items=$SID_TO_ITEMS_PATH"
echo "[INFO] semantic_report=$SEMANTIC_REPORT_PATH"
echo "[INFO] checkpoint=$CHECKPOINT_PATH"
echo "[INFO] predictions=$PREDICTIONS_PATH"
echo "[INFO] eval_report=$EVAL_REPORT_PATH"
