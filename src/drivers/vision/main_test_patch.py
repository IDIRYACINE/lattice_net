#!/usr/bin/env python3
"""Test entrypoint for the patchnet family.

Two differences from drivers/vision/main_test.py, which is left untouched:

  1. It registers models/patchnet, so --model conv_base|conv_lattice|... and the baselines
     resolve.
  2. It disables checkpoint saving.

On (2): main_test.py builds a CheckpointSaver and calls save_checkpoint() after
evaluating, which writes a full copy of the weights it was just handed by
--initial-checkpoint into the _test directory. That is pure duplication -- the
weights already exist under the training experiment. summary.csv and
confusion_matrix.csv are written by update_summary, not by the saver, so
stubbing the saver loses nothing that is read afterwards.

The stub returns (metric, epoch) because main_test.py unpacks the return value.
"""

from __future__ import annotations

import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import drivers.vision.main_test as base
import models.patchnet.net  # noqa: F401  (registers the configs)
import models.baselines.small  # noqa: F401  (registers shufflenet_v2_x05 / squeezenet1_1 / mobilenetv3_small)


class _NoSaveCheckpointSaver:
    """Same constructor signature as timm's CheckpointSaver; writes nothing."""

    def __init__(self, *args, **kwargs) -> None:
        self.best_metric = None
        self.best_epoch = None

    def save_checkpoint(self, epoch, metric=None):
        self.best_metric, self.best_epoch = metric, epoch
        return metric, epoch

    def save_recovery(self, *args, **kwargs):
        return None

    def find_recovery(self):
        return ''


base.CheckpointSaver = _NoSaveCheckpointSaver


if __name__ == "__main__":
    base.main()
