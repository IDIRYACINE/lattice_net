#!/usr/bin/env python3
"""Training entrypoint for the patchnet family (models/patchnet).

Wraps drivers/vision/main.py unchanged except for registering models/patchnet
so --model conv_base|conv_lattice|... and the three baselines resolve. No optimizer override:
no config has a learnable pooling exponent, so the plain timm decay/no-decay
split is right.
"""

from __future__ import annotations

import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import models.patchnet.net  # noqa: F401  (registers the configs)
import models.baselines.small  # noqa: F401  (registers shufflenet_v2_x05 / squeezenet1_1 / mobilenetv3_small)
from drivers.vision.main import main

if __name__ == "__main__":
    main()
