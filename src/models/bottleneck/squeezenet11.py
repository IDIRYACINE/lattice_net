import torch.nn as nn

try:
    from timm.models import register_model
except ImportError:
    from utility.registry import register_model

from torchvision.models import squeezenet1_1, SqueezeNet1_1_Weights

from .mobilenetv3 import _build_classifier


class SqueezeNetWrapper(nn.Module):
    def __init__(self,
                 num_classes=1000,
                 bottleneck_ratio=1,
                 cut_expansion=True,
                 nonlinear=False,
                 **kwargs):
        super(SqueezeNetWrapper, self).__init__()

        model = squeezenet1_1(
            weights=SqueezeNet1_1_Weights.IMAGENET1K_V1,
        )

        # FACTOR: cut_expansion (reduced vs full). Default True reproduces the
        # prior hardcoded "reduced" state (features[:-2] — SqueezeNet's tail is
        # two modules, hence -2 rather than -1). full keeps the final Fire block.
        # VERIFY: full dim (512) assumes SqueezeNet1.1's last Fire outputs 512;
        # confirm on first full run (shape mismatch here is self-reporting).
        if cut_expansion:
            self.backbone = model.features[:-2]
            last_conv_size = 384     # reduced: last expand layers removed
        else:
            self.backbone = model.features
            last_conv_size = 512     # full: final Fire block output  # VERIFY

        # Hooks (consistent with your pipeline)
        self.last_conv = nn.Identity()
        self.ria = nn.Identity()

        # Pooling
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
    model = SqueezeNetWrapper(
        num_classes=num_classes,
        bottleneck_ratio=bottleneck_ratio,
        weights=SqueezeNet1_1_Weights.IMAGENET1K_V1,
        **kwargs
    )
    return model


@register_model
def sq(num_classes=4, **kwargs):
    return _model(num_classes=num_classes, **kwargs)


@register_model
def sq_bt_2(num_classes=4, **kwargs):
    return _model(num_classes=num_classes, bottleneck_ratio=2, **kwargs)


@register_model
def sq_bt_4(num_classes=4, **kwargs):
    return _model(num_classes=num_classes, bottleneck_ratio=4, **kwargs)