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
  --eval-seq-path PATH
  --raw-seq-path PATH
  --item-sid-path PATH
  --sid-to-items-path PATH
  --semantic-report-path PATH
  --semantic-model NAME
  --rqvae-ckpt-path PATH
  --rqkmeans-config PATH
  --rqkmeans-ckpt-path PATH
  --item-fusion-config PATH
  --item-fusion-ckpt-path PATH
  --item-fusion-emb-path PATH
  --item-feat-path PATH
  --tokenizer-input-source SOURCE
  --checkpoint-path PATH
  --resume-checkpoint PATH
  --predictions-path PATH
  --eval-report-path PATH
  --user-feat-path PATH
  --num-workers N
  --click-action N
  --top-k N
  --beam-size N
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
CONFIG="${CONFIG:-$PROJECT_ROOT/configs/generative/sid_generator_encoder_decoder.yaml}"

# Use train/test parquet split by default to avoid train-eval leakage.
TRAIN_SEQ_PATH="${TRAIN_SEQ_PATH:-$PROJECT_ROOT/data/processed/splits/train.parquet}"
EVAL_SEQ_PATH="${EVAL_SEQ_PATH:-$PROJECT_ROOT/data/processed/splits/test.parquet}"
RAW_SEQ_PATH="${RAW_SEQ_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/seq}"
SPLIT_IF_MISSING="${SPLIT_IF_MISSING:-1}"
SPLIT_TEST_RATIO="${SPLIT_TEST_RATIO:-0.2}"
SPLIT_BATCH_SIZE="${SPLIT_BATCH_SIZE:-100000}"

SEMANTIC_DIR="${SEMANTIC_DIR:-$PROJECT_ROOT/data/processed/semantic_id}"
ITEM_FUSION_DIR="${ITEM_FUSION_DIR:-$PROJECT_ROOT/data/processed/item_fusion}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$PROJECT_ROOT/outputs/checkpoints}"
REPORT_DIR="${REPORT_DIR:-$PROJECT_ROOT/outputs/reports}"
LOG_ROOT="${LOG_ROOT:-$PROJECT_ROOT/outputs/logs}"

ITEM_SID_PATH="${ITEM_SID_PATH:-}"
SID_TO_ITEMS_PATH="${SID_TO_ITEMS_PATH:-}"
SEMANTIC_REPORT_PATH="${SEMANTIC_REPORT_PATH:-}"
SEMANTIC_IF_MISSING="${SEMANTIC_IF_MISSING:-1}"
SEMANTIC_MODEL="${SEMANTIC_MODEL:-rqvae}"
RQVAE_CONFIG="${RQVAE_CONFIG:-$PROJECT_ROOT/configs/rqvae/rqvae_mm81_default.yaml}"
RQKMEANS_CONFIG="${RQKMEANS_CONFIG:-}"
ITEM_FUSION_CONFIG="${ITEM_FUSION_CONFIG:-$PROJECT_ROOT/configs/item_fusion/item_fusion_default.yaml}"
MM_EMB_PATH="${MM_EMB_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/mm_emb/emb_82_1024_parquet}"
AUX_MM_EMB_PATH="${AUX_MM_EMB_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/mm_emb/emb_81_32_parquet}"
ITEM_FEAT_PATH="${ITEM_FEAT_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/item_feat}"
INDEXER_PATH="${INDEXER_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/indexer.pkl}"
TOKENIZER_INPUT_SOURCE="${TOKENIZER_INPUT_SOURCE:-item_fusion}"
ITEM_FUSION_CKPT_PATH="${ITEM_FUSION_CKPT_PATH:-}"
ITEM_FUSION_EMB_PATH="${ITEM_FUSION_EMB_PATH:-}"
RQVAE_CKPT_PATH="${RQVAE_CKPT_PATH:-}"
RQKMEANS_CKPT_PATH="${RQKMEANS_CKPT_PATH:-}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"
PREDICTIONS_PATH="${PREDICTIONS_PATH:-}"
EVAL_REPORT_PATH="${EVAL_REPORT_PATH:-}"
USER_FEAT_PATH="${USER_FEAT_PATH:-$PROJECT_ROOT/data/raw/TencentGR-1M/user_feat}"

NUM_WORKERS="${NUM_WORKERS:-2}"
CLICK_ACTION="${CLICK_ACTION:-1}"
TOP_K="${TOP_K:-30}"
BEAM_SIZE="${BEAM_SIZE:-2}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-tag)
      [[ $# -ge 2 ]] || { echo "[ERROR] --run-tag requires a value." >&2; exit 2; }
      RUN_TAG="$2"
      shift 2
      ;;
    --config)
      [[ $# -ge 2 ]] || { echo "[ERROR] --config requires a value." >&2; exit 2; }
      CONFIG="$2"
      shift 2
      ;;
    --train-seq-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --train-seq-path requires a value." >&2; exit 2; }
      TRAIN_SEQ_PATH="$2"
      shift 2
      ;;
    --eval-seq-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --eval-seq-path requires a value." >&2; exit 2; }
      EVAL_SEQ_PATH="$2"
      shift 2
      ;;
    --raw-seq-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --raw-seq-path requires a value." >&2; exit 2; }
      RAW_SEQ_PATH="$2"
      shift 2
      ;;
    --item-sid-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --item-sid-path requires a value." >&2; exit 2; }
      ITEM_SID_PATH="$2"
      shift 2
      ;;
    --sid-to-items-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --sid-to-items-path requires a value." >&2; exit 2; }
      SID_TO_ITEMS_PATH="$2"
      shift 2
      ;;
    --semantic-report-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --semantic-report-path requires a value." >&2; exit 2; }
      SEMANTIC_REPORT_PATH="$2"
      shift 2
      ;;
    --semantic-model)
      [[ $# -ge 2 ]] || { echo "[ERROR] --semantic-model requires a value." >&2; exit 2; }
      SEMANTIC_MODEL="$2"
      shift 2
      ;;
    --rqvae-ckpt-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --rqvae-ckpt-path requires a value." >&2; exit 2; }
      RQVAE_CKPT_PATH="$2"
      shift 2
      ;;
    --rqkmeans-config)
      [[ $# -ge 2 ]] || { echo "[ERROR] --rqkmeans-config requires a value." >&2; exit 2; }
      RQKMEANS_CONFIG="$2"
      shift 2
      ;;
    --rqkmeans-ckpt-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --rqkmeans-ckpt-path requires a value." >&2; exit 2; }
      RQKMEANS_CKPT_PATH="$2"
      shift 2
      ;;
    --item-fusion-config)
      [[ $# -ge 2 ]] || { echo "[ERROR] --item-fusion-config requires a value." >&2; exit 2; }
      ITEM_FUSION_CONFIG="$2"
      shift 2
      ;;
    --item-fusion-ckpt-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --item-fusion-ckpt-path requires a value." >&2; exit 2; }
      ITEM_FUSION_CKPT_PATH="$2"
      shift 2
      ;;
    --item-fusion-emb-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --item-fusion-emb-path requires a value." >&2; exit 2; }
      ITEM_FUSION_EMB_PATH="$2"
      shift 2
      ;;
    --item-feat-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --item-feat-path requires a value." >&2; exit 2; }
      ITEM_FEAT_PATH="$2"
      shift 2
      ;;
    --aux-mm-emb-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --aux-mm-emb-path requires a value." >&2; exit 2; }
      AUX_MM_EMB_PATH="$2"
      shift 2
      ;;
    --tokenizer-input-source)
      [[ $# -ge 2 ]] || { echo "[ERROR] --tokenizer-input-source requires a value." >&2; exit 2; }
      TOKENIZER_INPUT_SOURCE="$2"
      shift 2
      ;;
    --checkpoint-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --checkpoint-path requires a value." >&2; exit 2; }
      CHECKPOINT_PATH="$2"
      shift 2
      ;;
    --resume-checkpoint)
      [[ $# -ge 2 ]] || { echo "[ERROR] --resume-checkpoint requires a value." >&2; exit 2; }
      RESUME_CHECKPOINT="$2"
      shift 2
      ;;
    --predictions-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --predictions-path requires a value." >&2; exit 2; }
      PREDICTIONS_PATH="$2"
      shift 2
      ;;
    --eval-report-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --eval-report-path requires a value." >&2; exit 2; }
      EVAL_REPORT_PATH="$2"
      shift 2
      ;;
    --user-feat-path)
      [[ $# -ge 2 ]] || { echo "[ERROR] --user-feat-path requires a value." >&2; exit 2; }
      USER_FEAT_PATH="$2"
      shift 2
      ;;
    --num-workers)
      [[ $# -ge 2 ]] || { echo "[ERROR] --num-workers requires a value." >&2; exit 2; }
      NUM_WORKERS="$2"
      shift 2
      ;;
    --click-action)
      [[ $# -ge 2 ]] || { echo "[ERROR] --click-action requires a value." >&2; exit 2; }
      CLICK_ACTION="$2"
      shift 2
      ;;
    --top-k)
      [[ $# -ge 2 ]] || { echo "[ERROR] --top-k requires a value." >&2; exit 2; }
      TOP_K="$2"
      shift 2
      ;;
    --beam-size)
      [[ $# -ge 2 ]] || { echo "[ERROR] --beam-size requires a value." >&2; exit 2; }
      BEAM_SIZE="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ITEM_FUSION_CKPT_PATH="${ITEM_FUSION_CKPT_PATH:-$CHECKPOINT_DIR/item_fusion_${RUN_TAG}.pt}"
ITEM_FUSION_EMB_PATH="${ITEM_FUSION_EMB_PATH:-$ITEM_FUSION_DIR/item_fusion_emb_${RUN_TAG}.parquet}"
RQVAE_CKPT_PATH="${RQVAE_CKPT_PATH:-$CHECKPOINT_DIR/rqvae_ckpt_${RUN_TAG}.pt}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-$CHECKPOINT_DIR/sid_generator_${RUN_TAG}.pt}"
PREDICTIONS_PATH="${PREDICTIONS_PATH:-$REPORT_DIR/predictions_${RUN_TAG}.json}"
EVAL_REPORT_PATH="${EVAL_REPORT_PATH:-$REPORT_DIR/offline_eval_${RUN_TAG}.json}"

SPLIT_LOG_PATH="$LOG_ROOT/split_${RUN_TAG}.log"
TRAIN_RQVAE_LOG_PATH="$LOG_ROOT/train_rqvae_${RUN_TAG}.log"
TRAIN_RQKMEANS_LOG_PATH="$LOG_ROOT/train_rqkmeans_${RUN_TAG}.log"
TRAIN_ITEM_FUSION_LOG_PATH="$LOG_ROOT/train_item_fusion_${RUN_TAG}.log"
BUILD_ITEM_FUSION_LOG_PATH="$LOG_ROOT/build_item_fusion_embeddings_${RUN_TAG}.log"
BUILD_SEMANTIC_LOG_PATH="$LOG_ROOT/build_semantic_id_${RUN_TAG}.log"
TRAIN_LOG_PATH="$LOG_ROOT/train_sid_generator_${RUN_TAG}.log"
INFER_LOG_PATH="$LOG_ROOT/infer_sid_generator_${RUN_TAG}.log"
EVAL_LOG_PATH="$LOG_ROOT/eval_offline_${RUN_TAG}.log"

required_paths=(
  "$CONFIG"
)
for path in "${required_paths[@]}"; do
  if [[ ! -e "$path" ]]; then
    echo "[ERROR] Missing required path: $path" >&2
    exit 1
  fi
done

GENERATIVE_ARCH="$("$PYTHON_BIN" - "$CONFIG" <<'PY'
import sys
from pathlib import Path
import yaml

config_path = Path(sys.argv[1])
with config_path.open("r", encoding="utf-8") as handle:
    cfg = yaml.safe_load(handle) or {}
print(str(cfg.get("architecture", "encoder_decoder")).strip().lower())
PY
)"

if [[ -z "$RQKMEANS_CONFIG" ]]; then
  if [[ "$GENERATIVE_ARCH" == "encoder_decoder" ]]; then
    RQKMEANS_CONFIG="$PROJECT_ROOT/configs/rqkmeans/rqkmeans_encoder_decoder.yaml"
  else
    RQKMEANS_CONFIG="$PROJECT_ROOT/configs/rqkmeans/rqkmeans_dense_event_decoder.yaml"
  fi
fi

if [[ "$SEMANTIC_MODEL" == "rqkmeans" ]]; then
  mapfile -t rqkmeans_paths < <("$PYTHON_BIN" - "$PROJECT_ROOT" "$RQKMEANS_CONFIG" <<'PY'
import sys
from pathlib import Path
import yaml

project_root = Path(sys.argv[1]).resolve()
config_path = Path(sys.argv[2]).resolve()
with config_path.open("r", encoding="utf-8") as handle:
    cfg = yaml.safe_load(handle) or {}

required = {
    "checkpoint_dir": cfg.get("checkpoint_dir"),
    "checkpoint_filename": cfg.get("checkpoint_filename"),
    "semantic_id_dir": cfg.get("semantic_id_dir"),
    "item_sid_filename": cfg.get("item_sid_filename"),
    "sid_to_items_filename": cfg.get("sid_to_items_filename"),
    "report_filename": cfg.get("report_filename"),
}
missing = [key for key, value in required.items() if not value]
if missing:
    raise SystemExit(f"RQ-KMeans config missing required artifact keys: {missing}")

def resolve(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (project_root / path).resolve()

checkpoint_path = resolve(str(required["checkpoint_dir"])) / str(required["checkpoint_filename"])
semantic_dir = resolve(str(required["semantic_id_dir"]))
print(checkpoint_path)
print(semantic_dir / str(required["item_sid_filename"]))
print(semantic_dir / str(required["sid_to_items_filename"]))
print(semantic_dir / str(required["report_filename"]))
PY
  )
  if [[ ${#rqkmeans_paths[@]} -ne 4 ]]; then
    echo "[ERROR] Failed to resolve RQ-KMeans artifact paths from $RQKMEANS_CONFIG" >&2
    exit 1
  fi
  RQKMEANS_CKPT_PATH="${RQKMEANS_CKPT_PATH:-${rqkmeans_paths[0]}}"
  ITEM_SID_PATH="${ITEM_SID_PATH:-${rqkmeans_paths[1]}}"
  SID_TO_ITEMS_PATH="${SID_TO_ITEMS_PATH:-${rqkmeans_paths[2]}}"
  SEMANTIC_REPORT_PATH="${SEMANTIC_REPORT_PATH:-${rqkmeans_paths[3]}}"
else
  ITEM_SID_PATH="${ITEM_SID_PATH:-$SEMANTIC_DIR/item_sid_${RUN_TAG}.parquet}"
  SID_TO_ITEMS_PATH="${SID_TO_ITEMS_PATH:-$SEMANTIC_DIR/sid_to_items_${RUN_TAG}.json}"
  SEMANTIC_REPORT_PATH="${SEMANTIC_REPORT_PATH:-$SEMANTIC_DIR/semantic_id_report_${RUN_TAG}.json}"
  RQKMEANS_CKPT_PATH="${RQKMEANS_CKPT_PATH:-$CHECKPOINT_DIR/rqkmeans_ckpt_${RUN_TAG}.npz}"
fi

mkdir -p \
  "$SEMANTIC_DIR" \
  "$ITEM_FUSION_DIR" \
  "$CHECKPOINT_DIR" \
  "$REPORT_DIR" \
  "$LOG_ROOT" \
  "$(dirname "$ITEM_SID_PATH")" \
  "$(dirname "$SID_TO_ITEMS_PATH")" \
  "$(dirname "$SEMANTIC_REPORT_PATH")" \
  "$(dirname "$ITEM_FUSION_CKPT_PATH")" \
  "$(dirname "$ITEM_FUSION_EMB_PATH")" \
  "$(dirname "$RQVAE_CKPT_PATH")" \
  "$(dirname "$RQKMEANS_CKPT_PATH")" \
  "$(dirname "$CHECKPOINT_PATH")" \
  "$(dirname "$PREDICTIONS_PATH")" \
  "$(dirname "$EVAL_REPORT_PATH")"

if [[ ! -e "$TRAIN_SEQ_PATH" || ! -e "$EVAL_SEQ_PATH" ]]; then
  if [[ "$SPLIT_IF_MISSING" != "1" ]]; then
    echo "[ERROR] Missing split parquet and SPLIT_IF_MISSING=0" >&2
    exit 1
  fi
  if [[ ! -e "$RAW_SEQ_PATH" ]]; then
    echo "[ERROR] Missing RAW_SEQ_PATH for split generation: $RAW_SEQ_PATH" >&2
    exit 1
  fi
  echo "[INFO] Split parquet not found. Building train/test split from raw seq..."
  "$PYTHON_BIN" scripts/build_seq_split.py \
    --seq-path "$RAW_SEQ_PATH" \
    --output-dir "$(dirname "$TRAIN_SEQ_PATH")" \
    --test-ratio "$SPLIT_TEST_RATIO" \
    --batch-size "$SPLIT_BATCH_SIZE" \
    --train-name "$(basename "$TRAIN_SEQ_PATH")" \
    --test-name "$(basename "$EVAL_SEQ_PATH")" 2>&1 | tee "$SPLIT_LOG_PATH"
fi

if [[ ! -e "$ITEM_SID_PATH" || ! -e "$SID_TO_ITEMS_PATH" || ! -e "$SEMANTIC_REPORT_PATH" ]]; then
  if [[ "$SEMANTIC_IF_MISSING" != "1" ]]; then
    echo "[ERROR] Missing semantic_id artifacts and SEMANTIC_IF_MISSING=0" >&2
    exit 1
  fi
  if [[ "$TOKENIZER_INPUT_SOURCE" == "item_fusion" ]]; then
    semantic_config_path="$RQVAE_CONFIG"
    if [[ "$SEMANTIC_MODEL" == "rqkmeans" ]]; then
      semantic_config_path="$RQKMEANS_CONFIG"
    fi
    for path in "$semantic_config_path" "$ITEM_FUSION_CONFIG" "$MM_EMB_PATH" "$ITEM_FEAT_PATH" "$INDEXER_PATH"; do
      if [[ ! -e "$path" ]]; then
        echo "[ERROR] Missing item_fusion dependency: $path" >&2
        exit 1
      fi
    done
    if [[ -n "$AUX_MM_EMB_PATH" && ! -e "$AUX_MM_EMB_PATH" ]]; then
      echo "[ERROR] Missing auxiliary mm embedding path: $AUX_MM_EMB_PATH" >&2
      exit 1
    fi
    if [[ ! -e "$ITEM_FUSION_EMB_PATH" ]]; then
      if [[ ! -e "$ITEM_FUSION_CKPT_PATH" ]]; then
        echo "[INFO] Training item fusion checkpoint..."
        train_item_fusion_cmd=(
          "$PYTHON_BIN" scripts/train_item_fusion.py
          --project-root "$PROJECT_ROOT"
          --config "$ITEM_FUSION_CONFIG"
          --mm-emb-path "$MM_EMB_PATH"
          --item-feat-path "$ITEM_FEAT_PATH"
          --indexer-path "$INDEXER_PATH"
          --output-path "$ITEM_FUSION_CKPT_PATH"
        )
        if [[ -n "$AUX_MM_EMB_PATH" ]]; then
          train_item_fusion_cmd+=(--aux-mm-emb-path "$AUX_MM_EMB_PATH")
        fi
        "${train_item_fusion_cmd[@]}" 2>&1 | tee "$TRAIN_ITEM_FUSION_LOG_PATH"
      fi
      echo "[INFO] Building item fusion embeddings..."
      build_item_fusion_cmd=(
        "$PYTHON_BIN" scripts/build_item_fusion_embeddings.py
        --project-root "$PROJECT_ROOT"
        --config "$ITEM_FUSION_CONFIG"
        --mm-emb-path "$MM_EMB_PATH"
        --item-feat-path "$ITEM_FEAT_PATH"
        --indexer-path "$INDEXER_PATH"
        --checkpoint "$ITEM_FUSION_CKPT_PATH"
        --output-path "$ITEM_FUSION_EMB_PATH"
      )
      if [[ -n "$AUX_MM_EMB_PATH" ]]; then
        build_item_fusion_cmd+=(--aux-mm-emb-path "$AUX_MM_EMB_PATH")
      fi
      "${build_item_fusion_cmd[@]}" 2>&1 | tee "$BUILD_ITEM_FUSION_LOG_PATH"
    fi
  else
    semantic_config_path="$RQVAE_CONFIG"
    if [[ "$SEMANTIC_MODEL" == "rqkmeans" ]]; then
      semantic_config_path="$RQKMEANS_CONFIG"
    fi
    for path in "$semantic_config_path" "$MM_EMB_PATH" "$INDEXER_PATH"; do
      if [[ ! -e "$path" ]]; then
        echo "[ERROR] Missing semantic build dependency: $path" >&2
        exit 1
      fi
    done
  fi
  if [[ "$SEMANTIC_MODEL" == "rqvae" ]]; then
    if [[ ! -e "$RQVAE_CKPT_PATH" ]]; then
      echo "[INFO] Training RQ-VAE checkpoint..."
      if [[ "$TOKENIZER_INPUT_SOURCE" == "item_fusion" ]]; then
        train_rqvae_cmd=(
          "$PYTHON_BIN" scripts/train_rqvae.py
          --project-root "$PROJECT_ROOT"
          --config "$RQVAE_CONFIG"
          --embedding-path "$ITEM_FUSION_EMB_PATH"
          --embedding-source item_fusion_parquet
          --output-path "$RQVAE_CKPT_PATH"
        )
      else
        train_rqvae_cmd=(
          "$PYTHON_BIN" scripts/train_rqvae.py
          --project-root "$PROJECT_ROOT"
          --config "$RQVAE_CONFIG"
          --mm-emb-path "$MM_EMB_PATH"
          --indexer-path "$INDEXER_PATH"
          --output-path "$RQVAE_CKPT_PATH"
        )
      fi
      "${train_rqvae_cmd[@]}" 2>&1 | tee "$TRAIN_RQVAE_LOG_PATH"
    fi
    echo "[INFO] Building semantic IDs with RQ-VAE..."
    if [[ "$TOKENIZER_INPUT_SOURCE" == "item_fusion" ]]; then
      build_semantic_cmd=(
        "$PYTHON_BIN" scripts/build_semantic_id.py
        --project-root "$PROJECT_ROOT"
        --embedding-path "$ITEM_FUSION_EMB_PATH"
        --embedding-source item_fusion_parquet
        --indexer-path "$INDEXER_PATH"
        --rqvae-ckpt "$RQVAE_CKPT_PATH"
        --config "$RQVAE_CONFIG"
        --item-sid-path "$ITEM_SID_PATH"
        --sid-to-items-path "$SID_TO_ITEMS_PATH"
        --report-path "$SEMANTIC_REPORT_PATH"
      )
    else
      build_semantic_cmd=(
        "$PYTHON_BIN" scripts/build_semantic_id.py
        --project-root "$PROJECT_ROOT"
        --mm-emb-path "$MM_EMB_PATH"
        --indexer-path "$INDEXER_PATH"
        --rqvae-ckpt "$RQVAE_CKPT_PATH"
        --config "$RQVAE_CONFIG"
        --item-sid-path "$ITEM_SID_PATH"
        --sid-to-items-path "$SID_TO_ITEMS_PATH"
        --report-path "$SEMANTIC_REPORT_PATH"
      )
    fi
    "${build_semantic_cmd[@]}" 2>&1 | tee "$BUILD_SEMANTIC_LOG_PATH"
  elif [[ "$SEMANTIC_MODEL" == "rqkmeans" ]]; then
    if [[ ! -e "$RQKMEANS_CKPT_PATH" ]]; then
      echo "[INFO] Training RQ-KMeans checkpoint..."
      if [[ "$TOKENIZER_INPUT_SOURCE" == "item_fusion" ]]; then
        train_rqkmeans_cmd=(
          "$PYTHON_BIN" scripts/train_rqkmeans.py
          --project-root "$PROJECT_ROOT"
          --config "$RQKMEANS_CONFIG"
          --embedding-path "$ITEM_FUSION_EMB_PATH"
          --embedding-source item_fusion_parquet
          --indexer-path "$INDEXER_PATH"
          --output-path "$RQKMEANS_CKPT_PATH"
          --item-sid-path "$ITEM_SID_PATH"
          --sid-to-items-path "$SID_TO_ITEMS_PATH"
          --report-path "$SEMANTIC_REPORT_PATH"
        )
      else
        train_rqkmeans_cmd=(
          "$PYTHON_BIN" scripts/train_rqkmeans.py
          --project-root "$PROJECT_ROOT"
          --config "$RQKMEANS_CONFIG"
          --mm-emb-path "$MM_EMB_PATH"
          --indexer-path "$INDEXER_PATH"
          --output-path "$RQKMEANS_CKPT_PATH"
          --item-sid-path "$ITEM_SID_PATH"
          --sid-to-items-path "$SID_TO_ITEMS_PATH"
          --report-path "$SEMANTIC_REPORT_PATH"
        )
      fi
      "${train_rqkmeans_cmd[@]}" 2>&1 | tee "$TRAIN_RQKMEANS_LOG_PATH"
    fi
    if [[ ! -e "$ITEM_SID_PATH" || ! -e "$SID_TO_ITEMS_PATH" || ! -e "$SEMANTIC_REPORT_PATH" ]]; then
      echo "[ERROR] Missing RQ-KMeans semantic artifacts after end-to-end build." >&2
      exit 1
    fi
  else
    echo "[ERROR] Unsupported SEMANTIC_MODEL=$SEMANTIC_MODEL" >&2
    exit 1
  fi
fi

for path in "$ITEM_SID_PATH" "$SID_TO_ITEMS_PATH" "$SEMANTIC_REPORT_PATH"; do
  if [[ ! -e "$path" ]]; then
    echo "[ERROR] Missing required path after semantic build: $path" >&2
    exit 1
  fi
done

echo "[INFO] RUN_TAG=$RUN_TAG"
echo "[INFO] PYTHON_BIN=$PYTHON_BIN"
echo "[INFO] GENERATIVE_ARCH=$GENERATIVE_ARCH"
echo "[INFO] TOKENIZER_INPUT_SOURCE=$TOKENIZER_INPUT_SOURCE"
echo "[INFO] SEMANTIC_MODEL=$SEMANTIC_MODEL"
echo "[INFO] CONFIG=$CONFIG"
echo "[INFO] TRAIN_SEQ_PATH=$TRAIN_SEQ_PATH"
echo "[INFO] EVAL_SEQ_PATH=$EVAL_SEQ_PATH"
echo "[INFO] ITEM_FUSION_CKPT_PATH=$ITEM_FUSION_CKPT_PATH"
echo "[INFO] ITEM_FUSION_EMB_PATH=$ITEM_FUSION_EMB_PATH"
echo "[INFO] RQVAE_CKPT_PATH=$RQVAE_CKPT_PATH"
echo "[INFO] RQKMEANS_CONFIG=$RQKMEANS_CONFIG"
echo "[INFO] RQKMEANS_CKPT_PATH=$RQKMEANS_CKPT_PATH"
echo "[INFO] AUX_MM_EMB_PATH=$AUX_MM_EMB_PATH"
echo "[INFO] ITEM_SID_PATH=$ITEM_SID_PATH"
echo "[INFO] SID_TO_ITEMS_PATH=$SID_TO_ITEMS_PATH"
echo "[INFO] SEMANTIC_REPORT_PATH=$SEMANTIC_REPORT_PATH"
echo "[INFO] CHECKPOINT_PATH=$CHECKPOINT_PATH"
if [[ -n "$RESUME_CHECKPOINT" ]]; then
  echo "[INFO] RESUME_CHECKPOINT=$RESUME_CHECKPOINT"
fi
echo "[INFO] PREDICTIONS_PATH=$PREDICTIONS_PATH"
echo "[INFO] EVAL_REPORT_PATH=$EVAL_REPORT_PATH"

run_train() {
  local log_path="$1"
  local -a train_cmd=(
    "$PYTHON_BIN" scripts/train_sid_generator.py
    --item-sid-path "$ITEM_SID_PATH"
    --config "$CONFIG"
    --output-path "$CHECKPOINT_PATH"
    --click-action "$CLICK_ACTION"
    --num-workers "$NUM_WORKERS"
  )
  train_cmd+=(--seq-path "$TRAIN_SEQ_PATH")
  if [[ -n "$RESUME_CHECKPOINT" ]]; then
    train_cmd+=(--resume-checkpoint "$RESUME_CHECKPOINT")
  fi
  if [[ "$GENERATIVE_ARCH" != "encoder_decoder" && -e "$ITEM_FUSION_EMB_PATH" ]]; then
    train_cmd+=(--item-embedding-path "$ITEM_FUSION_EMB_PATH")
  fi
  if [[ -e "$USER_FEAT_PATH" ]]; then
    train_cmd+=(--user-feat-path "$USER_FEAT_PATH")
  fi
  "${train_cmd[@]}" 2>&1 | tee "$log_path"
}

echo "[INFO] Starting training..."
run_train "$TRAIN_LOG_PATH"

infer_cmd=(
  "$PYTHON_BIN" scripts/infer_sid_generator.py
  --item-sid-path "$ITEM_SID_PATH"
  --sid-to-items-path "$SID_TO_ITEMS_PATH"
  --checkpoint "$CHECKPOINT_PATH"
  --config "$CONFIG"
  --output-path "$PREDICTIONS_PATH"
  --top-k "$TOP_K"
  --beam-size "$BEAM_SIZE"
  --click-action "$CLICK_ACTION"
  --num-workers "$NUM_WORKERS"
)
infer_cmd+=(--seq-path "$EVAL_SEQ_PATH")
if [[ "$GENERATIVE_ARCH" != "encoder_decoder" && -e "$ITEM_FUSION_EMB_PATH" ]]; then
  infer_cmd+=(--item-embedding-path "$ITEM_FUSION_EMB_PATH")
fi
if [[ -e "$USER_FEAT_PATH" ]]; then
  infer_cmd+=(--user-feat-path "$USER_FEAT_PATH")
fi

echo "[INFO] Starting inference..."
"${infer_cmd[@]}" 2>&1 | tee "$INFER_LOG_PATH"

echo "[INFO] Starting offline eval..."
"$PYTHON_BIN" scripts/eval_offline.py \
  --predictions "$PREDICTIONS_PATH" \
  --output-path "$EVAL_REPORT_PATH" \
  --top-k-values 10 20 30 2>&1 | tee "$EVAL_LOG_PATH"

echo "[INFO] Done."
echo "[INFO] rqvae_ckpt=$RQVAE_CKPT_PATH"
echo "[INFO] rqkmeans_ckpt=$RQKMEANS_CKPT_PATH"
echo "[INFO] item_sid=$ITEM_SID_PATH"
echo "[INFO] sid_to_items=$SID_TO_ITEMS_PATH"
echo "[INFO] semantic_report=$SEMANTIC_REPORT_PATH"
echo "[INFO] checkpoint=$CHECKPOINT_PATH"
echo "[INFO] predictions=$PREDICTIONS_PATH"
echo "[INFO] eval_report=$EVAL_REPORT_PATH"
