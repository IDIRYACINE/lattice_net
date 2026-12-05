"""The three published lightweight baselines, as timm entrypoints.

    shufflenet_v2_x05     Ma et al., ECCV 2018   torchvision shufflenet_v2_x0_5
    squeezenet1_1         Iandola et al., 2016   torchvision squeezenet1_1
    mobilenetv3_small     Howard et al., ICCV 2019  torchvision mobilenet_v3_small

Why these three: they are the smallest standard member of each family, they are
what a reviewer names when a paper claims "lightweight", and they exist in
torchvision, so the architecture we compare against is the reference
implementation and not our reading of a paper.

Why a wrapper at all: drivers/vision/main.py calls timm.create_model with this
repo's extra kwargs (cut_expansion, nonlinear, bn_tf, ...). Stock factories
reject unknown kwargs, so each entrypoint here accepts **kwargs and uses only
num_classes. Everything else about the model is torchvision's default:
its own init, its own head dropout (SqueezeNet 0.5, MobileNetV3 0.2, ShuffleNet
none). That is deliberate -- the baseline is the model as published, trained
under OUR protocol (same optimiser, schedule, augmentation, seeds, selection).

Randomly initialised always; pretrained=True is refused so a baseline can never
quietly become a transfer-learning result.
"""

from __future__ import annotations

import torch.nn as nn

try:
    from timm.models import register_model
except ImportError:  # pragma: no cover
    from utility.registry import register_model

import torchvision.models as tvm

BASELINE_NAMES = ("shufflenet_v2_x05", "squeezenet1_1", "mobilenetv3_small")

_BUILDERS = {
    "shufflenet_v2_x05": tvm.shufflenet_v2_x0_5,
    "squeezenet1_1": tvm.squeezenet1_1,
    "mobilenetv3_small": tvm.mobilenet_v3_small,
}


def build_baseline(name: str, num_classes: int) -> nn.Module:
    ctor = _BUILDERS[name]
    try:                                   # torchvision >= 0.13
        return ctor(weights=None, num_classes=num_classes)
    except TypeError:                      # older torchvision
        return ctor(pretrained=False, num_classes=num_classes)


def _factory(name: str):
    def f(pretrained: bool = False, num_classes: int = 2, **kwargs) -> nn.Module:
        if pretrained:
            raise ValueError(f"{name}: baselines are trained from scratch only; pretrained refused")
        m = build_baseline(name, num_classes)
        m.num_classes = num_classes        # what the driver reads when --num-classes is unset
        return m
    f.__name__ = name
    return f


for _name in BASELINE_NAMES:
    globals()[_name] = register_model(_factory(_name))
