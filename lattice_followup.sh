#!/usr/bin/env bash
# Follow-up training arms for the ConvLatticeNet study.
#
#   ./lattice_followup.sh geometry   # independent kernel-width/dilation and 56px placement
#   ./lattice_followup.sh lr         # baseline LR sweep on Breast/RetinaMNIST
#   ./lattice_followup.sh ce         # cross-entropy control: conv_base + conv_lattice, 6 datasets, 3 seeds
#   ./lattice_followup.sh all
#
# Defaults match the paper protocol. DATA_ROOT should contain the *_224 image
# folders; ROOT defaults to ./patch, where the existing 1e-3 baseline runs live.
# Add 0.001 to LR_VALUES only if those reference runs are unavailable.
# Completed runs are skipped and interrupted runs resume from last.pth.tar.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  echo "usage: lattice_followup.sh geometry|lr|ce|all" >&2
  exit 1
}

[ "$#" -eq 1 ] || usage
SUITE="$1"
case "$SUITE" in geometry|lr|ce|all) ;; *) usage ;; esac

if [ -z "${PYTHON:-}" ]; then
  for P in venv/bin/python venv/Scripts/python.exe; do
    if [ -x "$P" ]; then PYTHON="$P"; break; fi
  done
  PYTHON="${PYTHON:-python}"
fi

DATA_ROOT="${DATA_ROOT:-./data}"
ROOT="${ROOT:-./patch}"
SEEDS="${SEEDS:-42 123 456 789 1337}"
LR_VALUES="${LR_VALUES:-0.0003 0.003}"
WORKERS="${WORKERS:-8}"
EVAL_WORKERS="${EVAL_WORKERS:-2}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
read -r -a EXTRA <<< "${EXTRA:-}"

dataset_spec() {
  case "$1" in
    derma)     DDIR="${DATA_ROOT}/dermamnist_224";     CFG="configs/patch_derma.yml" ;;
    breast)    DDIR="${DATA_ROOT}/breastmnist_224";    CFG="configs/patch_breast.yml" ;;
    pneumonia) DDIR="${DATA_ROOT}/pneumoniamnist_224"; CFG="configs/patch_pneumonia.yml" ;;
    organs)    DDIR="${DATA_ROOT}/organsmnist_224";    CFG="configs/patch_organs.yml" ;;
    retina)    DDIR="${DATA_ROOT}/retinamnist_224";    CFG="configs/patch_retina.yml" ;;
    blood)     DDIR="${DATA_ROOT}/bloodmnist_224";     CFG="configs/patch_blood.yml" ;;
    *) echo "unknown dataset: $1" >&2; return 1 ;;
  esac
}

run_one() { # dataset model seed learning_rate experiment [extra driver args...]
  local DS="$1" MODEL="$2" SEED="$3" LR="$4" EXP="$5"
  shift 5
  local ARM_ARGS=("$@")
  local OUT="${ROOT}/${DS}"
  dataset_spec "$DS"
  [ -f "$CFG" ] || { echo "missing config: $CFG" >&2; return 1; }
  if [ -f "${OUT}/${EXP}_test/summary.csv" ] && [ -f "${OUT}/${EXP}_val/summary.csv" ]; then
    echo "SKIP (done): ${DS}/${EXP}"
    return 0
  fi
  if [ "$DRY_RUN" = 1 ]; then
    [ -d "$DDIR" ] || echo "NOTE: data directory not found yet: $DDIR"
    echo "DRY ${DS}/${EXP} model=${MODEL} lr=${LR} seed=${SEED}"
    return 0
  fi
  [ -d "$DDIR" ] || { echo "missing dataset directory: $DDIR" >&2; return 1; }

  local RESUME=()
  [ ! -f "${OUT}/${EXP}/last.pth.tar" ] || RESUME=(--resume "${OUT}/${EXP}/last.pth.tar")
  mkdir -p "$OUT"
  echo "== train ${DS}/${EXP} model=${MODEL} lr=${LR} seed=${SEED}"
  "$PYTHON" src/drivers/vision/main_patch.py "$DDIR" \
    --config "$CFG" --output "$OUT" --experiment "$EXP" \
    --model "$MODEL" --seed "$SEED" --lr "$LR" \
    --workers "$WORKERS" --val-workers "$EVAL_WORKERS" \
    --cache-dataset --cache-tensors --use-multi-epochs-loader \
    --final-eval test,val --save-best-at-end \
    ${ARM_ARGS[@]+"${ARM_ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} ${RESUME[@]+"${RESUME[@]}"}
  [ -f "${OUT}/${EXP}/model_best.pth.tar" ] || {
    echo "missing best checkpoint after training: ${OUT}/${EXP}/model_best.pth.tar" >&2
    return 1
  }
}

run_geometry() {
  local DS MODEL SEED
  for DS in derma breast pneumonia organs retina blood; do
    for MODEL in conv_lattice_k3_d4 conv_lattice_k5_d4 conv_lattice_k7_d2 conv_lattice_k7_d1 conv_lattice_56; do
      for SEED in $SEEDS; do
        run_one "$DS" "$MODEL" "$SEED" 0.001 "${DS}_${MODEL}_s${SEED}"
      done
    done
  done
}

run_lr_sweep() {
  local DS MODEL SEED LR EXP LR_TAG
  for DS in breast retina; do
    for MODEL in shufflenet_v2_x05 squeezenet1_1 mobilenetv3_small; do
      for LR in $LR_VALUES; do
        for SEED in $SEEDS; do
          if [ "$LR" = "0.001" ] || [ "$LR" = "1e-3" ]; then
            EXP="${DS}_${MODEL}_s${SEED}"
          else
            LR_TAG="$(printf '%s' "$LR" | tr '.' 'p')"
            EXP="${DS}_${MODEL}_lr${LR_TAG}_s${SEED}"
          fi
          run_one "$DS" "$MODEL" "$SEED" "$LR" "$EXP"
        done
      done
    done
  done
}

# Reviewer control: the same two models under cross-entropy instead of the asymmetric loss.
# timm LabelSmoothingCrossEntropy keeps the label smoothing (0.1) of the asymmetric loss, so the
# only change is the focusing exponents. Three seeds (42 123 456), paired with the published runs.
run_ce_control() {
  local DS MODEL SEED
  for DS in derma breast pneumonia organs retina blood; do
    for MODEL in conv_base conv_lattice; do
      for SEED in ${CE_SEEDS:-42 123 456}; do
        run_one "$DS" "$MODEL" "$SEED" 0.001 "${DS}_${MODEL}_ce_s${SEED}" --loss-name cross_entropy
      done
    done
  done
}

if [ "$DRY_RUN" != 1 ] && [ "$SKIP_PREFLIGHT" != 1 ]; then
  echo "== preflight: PatchNet configs and follow-up arms"
  "$PYTHON" src/models/patchnet/preflight.py
fi

case "$SUITE" in
  geometry) run_geometry ;;
  lr) run_lr_sweep ;;
  ce) run_ce_control ;;
  all) run_geometry; run_lr_sweep ;;
esac
