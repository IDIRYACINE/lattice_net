#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# ConvLatticeNet paper: rebuild the data and rerun EVERY run of the paper, then the
# reviewer-requested cross-entropy control and the revision statistics.
#
#   ./conv_lattice.sh                  # everything: data -> 480 paper runs -> 36 CE runs -> 420 revision runs -> stats
#   ./conv_lattice.sh data             # only download + extract the six datasets
#   ./conv_lattice.sh paper            # only the 480 paper runs
#   ./conv_lattice.sh ce               # only the 36 cross-entropy control runs
#   ./conv_lattice.sh stats            # only the analysis (needs the runs)
#   ./conv_lattice.sh controls         # revision: capacity + dilation controls (90 runs)
#   ./conv_lattice.sh dermac           # revision: lesion-grouped DermaMNIST-C (40 runs)
#   ./conv_lattice.sh curves           # revision: learning curves at 10/25/50% of the training split (90 runs)
#   ./conv_lattice.sh lr               # revision: learning-rate search on breast + retina (200 runs)
#   ./conv_lattice.sh revision         # the four revision jobs above, then stats
#   DATASETS="breast retina" ./conv_lattice.sh paper     # a subset of datasets
#   NSHARDS=2 SHARD=0 ./conv_lattice.sh paper            # worker 0 of 2 (SHARD=1 on the other)
#   DRY_RUN=1 ./conv_lattice.sh        # print the job list and stop
#
# The paper grid (the published protocol, recovered from patch_run.sh / sweep.sh /
# patch_run_ln.sh as they were when the runs were made):
#   13 configurations x 6 datasets x 5 seeds = 390   conv_base, the earlier ladder, the three
#                                                    conv_lattice variants and three diagnostics
#    3 published baselines x 6 x 5           =  90   from scratch, same protocol
#   cross-entropy control: conv_base + conv_lattice x 6 x 3 seeds (42 123 456) = 36
# Revision controls (2026-12, the points raised by the external reader; same protocol, same
# run_one, results beside the paper runs under ./patch):
#   controls  conv_base_wide (conv_base widened to conv_lattice's parameter count, no stage) and
#             conv_lattice_k7_d1 / _k7_d2 (the SAME stage, same parameter count, 7x7 kernel at
#             dilation 1 and 2 instead of 4) x 6 datasets x 5 seeds                     =  90
#   dermac    DermaMNIST-C, the lesion-grouped split of Abhishek et al. (no lesion in two splits):
#             conv_base, conv_lattice, the three controls, the three baselines x 5 seeds =  40
#             -> ./patch/derma_c/derma_c_<model>_s<seed>; trains with configs/patch_derma.yml
#   curves    --train-fraction 0.10 / 0.25 / 0.50 of ONE dataset's training split, validation and
#             test untouched: conv_base, conv_lattice, three baselines x derma_c + organs
#             x seeds 42 123 456 -> <ds>_<model>_f<pct>_s<seed>. The subset is class-stratified,
#             drawn from the seed alone (every model at a seed sees the same images) and nested
#             (10% inside 25% inside 50%). The 100% point is the existing full run.      =  90
#   lr        learning rates 1e-4 3e-4 3e-3 1e-2 around the paper's 1e-3, for conv_base,
#             conv_lattice and the three baselines on breast + retina x 5 seeds
#             -> <ds>_<model>_lr<rate>_s<seed>. The rate is then chosen per model and dataset on
#             the mean VALIDATION AUC and the test AUC is read at that rate.             = 200
# Each run: train 60 epochs (configs/patch_<ds>.yml), keep model_best (best validation AUC),
# evaluate it on test and on val (val is where tau is tuned). Datasets in the original order,
# blood last; seeds outer, models inner, so a cut queue still leaves complete seed rows.
#
# Output: ./patch/<ds>/<ds>_<model>_s<seed>{,_test,_val}/ -- the root that
# src/inspect/make_lattice_tables.py and src/inspect/lattice_revision_stats.py read.
# CE runs are <ds>_<model>_ce_s<seed>. Only model_best.pth.tar is kept per run.
#
# ALWAYS RESUMES: a run with both _test and _val summaries is skipped; an interrupted one
# resumes from last.pth.tar; a run with _test but no _val is redone.
#
# The reruns will NOT be bit-identical to the published numbers (cuDNN benchmark is on),
# so every table of the paper has to be regenerated from the new runs, not patched.
#
# Knobs: DATASETS SEEDS CE_SEEDS DATA_ROOT ROOT WORKERS PYTHON NSHARDS SHARD DRY_RUN KEEP_GOING EXTRA
#        CTRL_DATASETS CURVE_DATASETS CURVE_FRACTIONS CURVE_SEEDS LR_DATASETS LR_VALUES LR_SEEDS
# -----------------------------------------------------------------------------
set -u
cd "$(dirname "$0")" || exit 1

JOB="${1:-all}"
case "$JOB" in all|data|paper|ce|stats|controls|dermac|curves|lr|revision) ;; *)
  echo "usage: conv_lattice.sh [all|data|paper|ce|stats|controls|dermac|curves|lr|revision]" >&2; exit 1 ;;
esac

if [ -z "${PYTHON:-}" ]; then
  for P in venv/bin/python venv/Scripts/python.exe .venv/bin/python .venv/Scripts/python.exe; do
    [ -x "$P" ] && { PYTHON="$P"; break; }
  done
  PYTHON="${PYTHON:-python}"
fi

DATASETS="${DATASETS:-derma breast pneumonia organs retina blood}"
SEEDS="${SEEDS:-42 123 456 789 1337}"
CE_SEEDS="${CE_SEEDS:-42 123 456}"
DATA_ROOT="${DATA_ROOT:-./data}"
ROOT="${ROOT:-./patch}"
WORKERS="${WORKERS:-8}"
DRY_RUN="${DRY_RUN:-0}"
SHARD="${SHARD:-0}"
NSHARDS="${NSHARDS:-1}"
read -ra EXTRA <<< "${EXTRA:-}"

MODELS="conv_base latelocal latefold_ds latefold_cs latefold_dp latefold_c latefold_d \
conv_lattice conv_lattice_pre conv_lattice2 latelocal_bn conv_base_ln conv_lattice_ln"
BASELINES="shufflenet_v2_x05 squeezenet1_1 mobilenetv3_small"
CE_MODELS="conv_base conv_lattice"

# revision controls
CTRL_MODELS="conv_base_wide conv_lattice_k7_d1 conv_lattice_k7_d2"
CTRL_DATASETS="${CTRL_DATASETS:-$DATASETS}"
DERMAC_MODELS="conv_base conv_lattice $CTRL_MODELS $BASELINES"
CURVE_MODELS="conv_base conv_lattice $BASELINES"
CURVE_DATASETS="${CURVE_DATASETS:-derma_c organs}"
CURVE_FRACTIONS="${CURVE_FRACTIONS:-0.10 0.25 0.50}"
CURVE_SEEDS="${CURVE_SEEDS:-42 123 456}"
LR_MODELS="conv_base conv_lattice $BASELINES"
LR_DATASETS="${LR_DATASETS:-breast retina}"
LR_VALUES="${LR_VALUES:-0.0001 0.0003 0.003 0.01}"
LR_SEEDS="${LR_SEEDS:-$SEEDS}"

for DS in $DATASETS; do
  case "$DS" in derma|breast|pneumonia|organs|retina|blood) ;; *)
    echo "unknown dataset $DS" >&2; exit 1 ;;
  esac
done

FAILED=0
fail() {
  echo "FAILED: $1" >&2
  FAILED=$((FAILED + 1))
  [ "${KEEP_GOING:-0}" = 1 ] || exit 1
}

# dataset key -> config and image folder. derma_c is DermaMNIST on the lesion-grouped split: the
# same seven class folders as derma, so it trains with the derma config unchanged.
ds_paths() { # ds -> DS_CFG DS_DIR
  case "$1" in
    derma_c) DS_CFG="configs/patch_derma.yml"; DS_DIR="${DATA_ROOT}/dermamnist_c_224" ;;
    *)       DS_CFG="configs/patch_$1.yml";    DS_DIR="${DATA_ROOT}/$1mnist_224" ;;
  esac
}

need_derma_c() { # build data/dermamnist_c_224 from the published corrected archive if absent
  [ "$DRY_RUN" = 1 ] && return 0
  if [ ! -d "${DATA_ROOT}/dermamnist_c_224/train" ]; then
    [ "$DATA_ROOT" = "./data" ] || { echo "prepare_dermamnist_c.py writes ./data; DATA_ROOT must be ./data" >&2; exit 1; }
    echo "== data: DermaMNIST-C is missing, building it (downloads 1.1 GB once)"
    $PYTHON tools/prepare_dermamnist_c.py || { echo "DermaMNIST-C preparation failed" >&2; exit 1; }
  fi
}

# --- data ---------------------------------------------------------------------
do_data() {
  local FLAGS=""
  for DS in $DATASETS; do FLAGS="$FLAGS ${DS}mnist"; done
  echo "== data: download + extract [$DATASETS] into $DATA_ROOT (configs are compared, never written)"
  [ "$DRY_RUN" = 1 ] && return 0
  [ "$DATA_ROOT" = "./data" ] || { echo "prepare_medmnist.py writes ./data; DATA_ROOT must be ./data" >&2; exit 1; }
  $PYTHON tools/prepare_medmnist.py --extract-only $FLAGS || { echo "data preparation failed" >&2; exit 1; }
}

# --- one dataset's checks, once -------------------------------------------------
check_dataset() { # ds
  ds_paths "$1"
  local DS="$1" CFG="$DS_CFG" DIR="$DS_DIR" NCLS
  [ -f "$CFG" ] || { echo "missing $CFG" >&2; return 1; }
  [ -d "$DIR/train" ] || { echo "missing $DIR -- run ./conv_lattice.sh data" >&2; return 1; }
  NCLS=$(awk '/^num_classes:/ {print $2; exit}' "$CFG")
  $PYTHON src/models/patchnet/preflight.py "$NCLS" >/dev/null || { echo "preflight failed ($DS)" >&2; return 1; }
  $PYTHON - "$DIR" "$NCLS" <<'PY' || return 1
import os, sys
root, ncls = sys.argv[1], int(sys.argv[2])
seen = {s: sorted(e.name for e in os.scandir(os.path.join(root, s)) if e.is_dir())
        for s in ("train", "val", "test")}
bad = [s for s in seen if len(seen[s]) != ncls] or (seen["train"] != seen["val"] or seen["train"] != seen["test"])
empty = [f"{s}/{c}" for s in seen for c in seen[s]
         if not any(e.is_file() for e in os.scandir(os.path.join(root, s, c)))]
if bad or empty:
    print(f"FAIL {root}: class folders {seen}, empty {empty}, num_classes {ncls}")
    sys.exit(1)
print(f"dataset ok: {root}, {ncls} classes {seen['train']}")
PY
}

# --- one run, exactly the published protocol ----------------------------------
IDX=0
run_one() { # ds model seed exp [extra args]
  local DS="$1" MODEL="$2" SEED="$3" EXP="$4"
  shift 4
  ds_paths "$DS"
  local ARM=("$@") CFG="$DS_CFG" DIR="$DS_DIR" OUT="${ROOT}/${DS}"
  IDX=$((IDX + 1))
  if [ "$NSHARDS" -gt 1 ] && [ $(( (IDX - 1) % NSHARDS )) -ne "$SHARD" ]; then return 0; fi
  if [ -f "${OUT}/${EXP}_test/summary.csv" ] && [ -f "${OUT}/${EXP}_val/summary.csv" ]; then
    echo "SKIP (done): $EXP"; return 0
  fi
  if [ "$DRY_RUN" = 1 ]; then echo "DRY $EXP  model=$MODEL seed=$SEED ${ARM[*]+${ARM[*]}}"; return 0; fi
  rm -rf "${OUT}/${EXP}_test" "${OUT}/${EXP}_val"
  mkdir -p "$OUT"
  local RESUME=()
  [ -f "${OUT}/${EXP}/last.pth.tar" ] && RESUME=(--resume "${OUT}/${EXP}/last.pth.tar")

  echo "== train $EXP"
  $PYTHON src/drivers/vision/main_patch.py "$DIR" \
    --config "$CFG" --output "$OUT" --experiment "$EXP" \
    --model "$MODEL" --seed "$SEED" --workers "$WORKERS" \
    --cache-dataset --cache-tensors --use-multi-epochs-loader \
    ${ARM[@]+"${ARM[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} ${RESUME[@]+"${RESUME[@]}"} \
    || { fail "train $EXP"; return 1; }
  local BEST="${OUT}/${EXP}/model_best.pth.tar"
  [ -f "$BEST" ] || { fail "no model_best for $EXP"; return 1; }

  for SPLIT in test val; do
    echo "== $SPLIT $EXP (best val checkpoint)"
    $PYTHON src/drivers/vision/main_test_patch.py "$DIR" \
      --config "$CFG" --output "$OUT" --experiment "${EXP}_${SPLIT}" \
      --model "$MODEL" --seed "$SEED" --no-aug --batch-size 32 --workers "$WORKERS" \
      --test-split "$SPLIT" --initial-checkpoint "$BEST" ${ARM[@]+"${ARM[@]}"} \
      || { fail "$SPLIT eval $EXP"; return 1; }
  done
  rm -f "${OUT}/${EXP}"/checkpoint-*.pth.tar "${OUT}/${EXP}/last.pth.tar"
}

record_versions() { # the paper's reproducibility paragraph is filled from this file
  [ "$DRY_RUN" = 1 ] && return 0
  mkdir -p "$ROOT"
  $PYTHON - > "${ROOT}/versions.txt" <<'PY' || echo "could not record versions" >&2
import platform, sys
import torch, torchvision, timm, sklearn, numpy
print("python", sys.version.split()[0]); print("os", platform.platform())
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("torchvision", torchvision.__version__); print("timm", timm.__version__)
print("scikit-learn", sklearn.__version__); print("numpy", numpy.__version__)
PY
  echo "== versions: $(tr '\n' ';' < "${ROOT}/versions.txt")"
}

do_paper() {
  record_versions
  echo "== paper grid: 13 configs + 3 baselines x [$DATASETS] x seeds [$SEEDS]"
  local DS SEED MODEL
  for DS in $DATASETS; do
    [ "$DRY_RUN" = 1 ] || check_dataset "$DS" || exit 1
    for SEED in $SEEDS; do
      for MODEL in $MODELS $BASELINES; do
        run_one "$DS" "$MODEL" "$SEED" "${DS}_${MODEL}_s${SEED}"
      done
    done
  done
}

do_ce() {
  # timm LabelSmoothingCrossEntropy: same smoothing (0.1) as the asymmetric loss, so the only
  # change is the focusing exponents.
  echo "== cross-entropy control: [$CE_MODELS] x [$DATASETS] x seeds [$CE_SEEDS]"
  local DS SEED MODEL
  for DS in $DATASETS; do
    [ "$DRY_RUN" = 1 ] || check_dataset "$DS" || exit 1
    for SEED in $CE_SEEDS; do
      for MODEL in $CE_MODELS; do
        run_one "$DS" "$MODEL" "$SEED" "${DS}_${MODEL}_ce_s${SEED}" --loss-name cross_entropy
      done
    done
  done
}

# --- revision controls --------------------------------------------------------
do_controls() {
  echo "== controls (capacity + dilation): [$CTRL_MODELS] x [$CTRL_DATASETS] x seeds [$SEEDS]"
  local DS SEED MODEL
  for DS in $CTRL_DATASETS; do
    [ "$DRY_RUN" = 1 ] || check_dataset "$DS" || exit 1
    for SEED in $SEEDS; do
      for MODEL in $CTRL_MODELS; do
        run_one "$DS" "$MODEL" "$SEED" "${DS}_${MODEL}_s${SEED}"
      done
    done
  done
}

do_dermac() {
  echo "== DermaMNIST-C (lesion-grouped split): [$DERMAC_MODELS] x seeds [$SEEDS]"
  need_derma_c
  [ "$DRY_RUN" = 1 ] || check_dataset derma_c || exit 1
  local SEED MODEL
  for SEED in $SEEDS; do
    for MODEL in $DERMAC_MODELS; do
      run_one derma_c "$MODEL" "$SEED" "derma_c_${MODEL}_s${SEED}"
    done
  done
}

do_curves() {
  # the 100% point is the full run (paper grid, or dermac for derma_c); only the fractions run here
  echo "== learning curves: [$CURVE_MODELS] x [$CURVE_DATASETS] x fractions [$CURVE_FRACTIONS] x seeds [$CURVE_SEEDS]"
  local DS SEED MODEL FRAC PCT
  for DS in $CURVE_DATASETS; do
    [ "$DS" = derma_c ] && need_derma_c
    [ "$DRY_RUN" = 1 ] || check_dataset "$DS" || exit 1
    for FRAC in $CURVE_FRACTIONS; do
      PCT=$(awk -v f="$FRAC" 'BEGIN { printf "%02d", f * 100 + 0.5 }')
      for SEED in $CURVE_SEEDS; do
        for MODEL in $CURVE_MODELS; do
          run_one "$DS" "$MODEL" "$SEED" "${DS}_${MODEL}_f${PCT}_s${SEED}" --train-fraction "$FRAC"
        done
      done
    done
  done
}

do_lr() {
  # 1e-3 is the paper run itself (<ds>_<model>_s<seed>), so it is not repeated
  echo "== learning-rate search: [$LR_MODELS] x [$LR_DATASETS] x rates [$LR_VALUES] x seeds [$LR_SEEDS]"
  local DS SEED MODEL LR TAG
  for DS in $LR_DATASETS; do
    [ "$DRY_RUN" = 1 ] || check_dataset "$DS" || exit 1
    for LR in $LR_VALUES; do
      case "$LR" in 0.001|1e-3) echo "skip lr $LR: it is the paper run"; continue ;; esac
      TAG=$(printf '%s' "$LR" | tr '.' 'p')
      for SEED in $LR_SEEDS; do
        for MODEL in $LR_MODELS; do
          run_one "$DS" "$MODEL" "$SEED" "${DS}_${MODEL}_lr${TAG}_s${SEED}" --lr "$LR"
        done
      done
    done
  done
}

do_stats() {
  [ "$DRY_RUN" = 1 ] && { echo "== stats (skipped in dry run)"; return 0; }
  if [ "$NSHARDS" -gt 1 ]; then
    echo "== sharded worker: no stats. Merge every shard's $ROOT, then run ./conv_lattice.sh stats"
    return 0
  fi
  echo "== revision statistics (writes the paper's analysis/ folder only)"
  $PYTHON src/inspect/lattice_revision_stats.py --data-root "$DATA_ROOT" || fail "lattice_revision_stats.py"
  echo "== control statistics (DermaMNIST-C, capacity/dilation, learning curves, learning-rate search)"
  $PYTHON src/inspect/lattice_controls_stats.py || fail "lattice_controls_stats.py"
  echo "== tables are NOT regenerated automatically (they overwrite the paper's tables/)."
  echo "   when every run is in:"
  echo "     $PYTHON src/inspect/make_lattice_tables.py        # tables + analysis/all_runs.csv"
  echo "     $PYTHON src/inspect/lattice_mixed_effects.py      # pooled stats from that all_runs.csv"
}

case "$JOB" in
  all)   do_data; do_paper; do_ce; do_controls; do_dermac; do_curves; do_lr; do_stats ;;
  controls) do_controls ;;
  dermac)   do_dermac ;;
  curves)   do_curves ;;
  lr)       do_lr ;;
  revision) do_controls; do_dermac; do_curves; do_lr; do_stats ;;
  data)  do_data ;;
  paper) do_paper ;;
  ce)    do_ce ;;
  stats) do_stats ;;
esac

echo "== done ($JOB), $FAILED failed"
[ "$FAILED" = 0 ]
