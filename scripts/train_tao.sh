#!/usr/bin/env bash
# Run TAO metric-learning training in the TAO container.
#
#   bash scripts/train_tao.sh                    # train, 20 epochs
#   bash scripts/train_tao.sh --epochs 1         # smoke test
#   bash scripts/train_tao.sh --batch 16         # if 32 OOMs on 6 GB
#   bash scripts/train_tao.sh --task evaluate
#
# Run from the WSL Ubuntu shell. Data lives on the WSL filesystem, not /mnt/c:
# TAO re-reads the dataset every epoch and the 9p mount would throttle the GPU.

set -uo pipefail

IMG=nvcr.io/nvidia/tao/tao-toolkit:5.5.0-pyt
DATA=${DATA:-/home/phill/card-training}
MODELS=${MODELS:-/home/phill/tao-models/retail_object_recognition_vtrainable_v1.0}
RESULTS=${RESULTS:-/home/phill/tao-results}
SPECS=${SPECS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../specs" && pwd)}

TASK=train
EPOCHS=""
BATCH=""

while [ $# -gt 0 ]; do
    case "$1" in
        --task)   TASK="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --batch)  BATCH="$2"; shift 2 ;;
        *) echo "unknown arg: $1"; exit 1 ;;
    esac
done

for d in "$DATA/train" "$DATA/reference" "$DATA/query" "$MODELS" "$SPECS"; do
    [ -e "$d" ] || { echo "missing: $d"; exit 1; }
done
mkdir -p "$RESULTS"

# Hydra overrides for the knobs worth changing without editing the spec.
OVERRIDES=()
if [ -n "$EPOCHS" ]; then
    OVERRIDES+=("train.num_epochs=$EPOCHS")
    # TAO asserts checkpoint_interval <= num_epochs, so a short smoke run with
    # the spec's interval of 5 would abort before training starts.
    if [ "$EPOCHS" -lt 5 ]; then
        OVERRIDES+=("train.checkpoint_interval=$EPOCHS")
    fi
fi
[ -n "$BATCH" ]  && OVERRIDES+=("train.batch_size=$BATCH" "train.val_batch_size=$BATCH")

echo "=== TAO $TASK ==="
echo "  data:    $DATA  ($(ls "$DATA/train" | wc -l) classes)"
echo "  weights: $MODELS"
echo "  results: $RESULTS"
[ ${#OVERRIDES[@]} -gt 0 ] && echo "  overrides: ${OVERRIDES[*]}"
echo

# --ipc=host and the ulimits are required, not optional: the container warns that
# the default 64 MB SHMEM is too small for TAO, and dataloader workers die
# without it. --gpus all is what exposes the 1660 SUPER through WSL.
docker run --rm --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v "$DATA":/data:ro \
    -v "$MODELS":/models:ro \
    -v "$RESULTS":/results \
    -v "$SPECS":/specs:ro \
    -e PYTHONUNBUFFERED=1 \
    -e TAO_VISIBLE_DEVICES=0 \
    -e TAO_TOOLKIT_VERSION=5.5.0 \
    "$IMG" \
    python -m nvidia_tao_pytorch.cv.metric_learning_recognition.scripts."$TASK" \
        --config-path /specs \
        --config-name ml_recog_train \
        "${OVERRIDES[@]}"
