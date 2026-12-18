# ConvLatticeNet

Code for *ConvLatticeNet: a parameter-compact convolutional neural network with a single dilated
lattice stage for small and class-imbalanced medical image classification* (MedMNIST, 224×224).

The model is compact in parameters (fewer than 100,000), not in computation: it needs more
multiply–accumulates than ShuffleNetV2 ×0.5 and MobileNetV3-Small.

ConvLatticeNet is a plain dense convolutional backbone (ConvBase) plus one residual,
weight-shared, zero-initialised stage at 28×28: depthwise 3×3, depthwise 7×7 with dilation 4,
then a pointwise 1×1, each followed by GroupNorm(1) and Hardswish.

| Model | Parameters (2 classes) |
|---|---|
| `conv_base` | 85,338 |
| `conv_lattice` (ConvLatticeNet) | 96,858 |

## Layout

```
src/models/patchnet/        ConvBase, ConvLatticeNet, every ablation and control configuration
src/models/baselines/       ShuffleNetV2 x0.5, SqueezeNet 1.1, MobileNetV3-Small (torchvision, from scratch)
src/drivers/vision/         training (main_patch.py) and evaluation (main_test_patch.py), timm-based
configs/patch_<ds>.yml      the shared training configuration per dataset
tools/                      dataset preparation (MedMNIST at 224, DermaMNIST-C) and threshold tuning
src/inspect/                every table, figure and number of the paper, from the saved predictions
conv_lattice.sh             every run of the paper (data, 480 main runs, controls, statistics)
lattice_followup.sh         kernel-width / dilation / 56x56 placement, learning-rate search, CE control
src/benchmark_lattice_efficiency.py   batch-one latency and memory (--device cpu | cuda)
versions.txt                the software versions of the runs
```

## Reproduce

```
pip install -r requirements.txt
./conv_lattice.sh data
./conv_lattice.sh
./lattice_followup.sh geometry
```

Together these are the 1,026 runs of the paper: 480 main runs (13 ablation configurations and
3 baselines, 6 datasets, 5 seeds) and 546 control and follow-up runs.

Training needs a CUDA GPU. Runs land in `./patch/<dataset>/<run>`; each keeps the
best-validation-AUC checkpoint and writes the per-sample test and validation predictions
(`<run>_test/confusion_matrix.csv`, `<run>_val/confusion_matrix.csv`).

## Saved predictions and the paper's numbers

The per-sample predictions of every run in the paper are attached to the
[v1.0 release](https://github.com/IDIRYACINE/lattice_net/releases) as
`lattice_net_predictions.tar.gz`. Extract it at the repository root (it creates `patch/` and the latency measurements under `paper/analysis/`), then

```
DATA_ROOT=data python src/inspect/lattice_costs.py
DATA_ROOT=data python src/inspect/make_lattice_tables.py
DATA_ROOT=data python src/inspect/lattice_mixed_effects.py
DATA_ROOT=data python src/inspect/lattice_runtime_table.py
DATA_ROOT=data python src/inspect/lattice_paper_numbers.py --boot 2000
python src/inspect/lattice_paired_ci.py
python src/inspect/lattice_check_claims.py
```

`DATA_ROOT` must hold the prepared image folders (`./conv_lattice.sh data`): the
logit-adjustment operating point uses the training-split class prior read from them. Outputs go
to `paper/` (tables, number macros, figures).

DermaMNIST-C: the paper's runs used the earlier class-folder layout of
`tools/prepare_dermamnist_c.py`; to reanalyse them, prepare it with `--legacy-order`.
