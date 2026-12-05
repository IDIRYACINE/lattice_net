import torch.nn as nn

try:
    from timm.models import register_model
except ImportError:
    from utility.registry import register_model

from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


def _build_classifier(in_features, num_classes, bottleneck_ratio, nonlinear):
    """Shared bottleneck-head builder for all backbones.

    ratio == 1  -> single Linear (no bottleneck; linear/nonlinear coincide, so
                   `nonlinear` is a no-op here, matching the paper's footnote).
    ratio  > 1  -> two Linears with an optional Hardswish between them.
                   FACTOR: nonlinear=True inserts nn.Hardswish() (previously the
                   commented-out line); nonlinear=False (default) is the linear
                   bottleneck, reproducing the prior source state.
    """
    if bottleneck_ratio == 1:
        return nn.Sequential(nn.Linear(in_features, num_classes))
    hidden = in_features // bottleneck_ratio
    layers = [nn.Linear(in_features, hidden)]
    if nonlinear:
        layers.append(nn.Hardswish())
    layers.append(nn.Linear(hidden, num_classes))
    return nn.Sequential(*layers)


class MobileNetV3Wrapper(nn.Module):
    def __init__(self,
                 num_classes=1000,
                 bottleneck_ratio=1,
                 cut_expansion=True,
                 nonlinear=False,
                 **kwargs):
        super(MobileNetV3Wrapper, self).__init__()

        model = mobilenet_v3_small(
            weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1,
        )

        # FACTOR: cut_expansion (reduced vs full). True drops the final
        # channel-expansion layer (features[-1]); False keeps it. This changes
        # the classifier's input width, so last_conv_size is selected to match.
        # Default True reproduces the prior hardcoded "reduced" source state.
        if cut_expansion:
            self.backbone = model.features[:-1]
            last_conv_size = 96      # reduced: features[-1] removed
        else:
            self.backbone = model.features
            last_conv_size = 576     # full: MobileNetV3-small final conv (96->576)

        self.last_conv = nn.Identity()
        self.ria = nn.Identity()

        self.avgpool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1)
        )

        self.classifier = _build_classifier(
            last_conv_size, num_classes, bottleneck_ratio, nonlinear)

    def get_classifier(self):
        return self.classifier

    def forward(self, x):
        x = self.backbone(x)
        x = self.ria(x)
        x = self.last_conv(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


def _model(num_classes=1000, bottleneck_ratio=1, **kwargs):
    model = MobileNetV3Wrapper(
        num_classes=num_classes,
        bottleneck_ratio=bottleneck_ratio,
        weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1,
        **kwargs
    )
    return model


@register_model
def mb3(num_classes=4, **kwargs):
    return _model(num_classes=num_classes, **kwargs)


@register_model
def mb3_bt_2(num_classes=4, **kwargs):
    return _model(num_classes=num_classes, bottleneck_ratio=2, **kwargs)


@register_model
def mb3_bt_4(num_classes=4, **kwargs):
    return _model(num_classes=num_classes, bottleneck_ratio=4, **kwargs)