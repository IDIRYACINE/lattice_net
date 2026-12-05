import torch.nn as nn

try:
    from timm.models import register_model
except ImportError:
    from utility.registry import register_model

from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from .mobilenetv3 import _build_classifier


class MobileNetWrapper(nn.Module):
    def __init__(self,
                 num_classes=1000,
                 bottleneck_ratio=1,
                 cut_expansion=True,
                 nonlinear=False,
                 **kwargs):
        super(MobileNetWrapper, self).__init__()

        model = mobilenet_v2(
            weights=MobileNet_V2_Weights.IMAGENET1K_V1,
        )

        # FACTOR: cut_expansion (reduced vs full). Default True reproduces the
        # prior hardcoded "reduced" source state (features[-1] dropped).
        if cut_expansion:
            self.backbone = model.features[:-1]
            last_conv_size = 320     # reduced: last expand layer removed
        else:
            self.backbone = model.features
            last_conv_size = 1280    # full: MobileNetV2 final conv (320->1280)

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
    model = MobileNetWrapper(
        num_classes=num_classes,
        bottleneck_ratio=bottleneck_ratio,
        weights=MobileNet_V2_Weights.IMAGENET1K_V1,
        **kwargs
    )
    return model


@register_model
def mb2(num_classes=4, **kwargs):
    return _model(num_classes=num_classes, **kwargs)


@register_model
def mb2_bt_2(num_classes=4, **kwargs):
    return _model(num_classes=num_classes, bottleneck_ratio=2, **kwargs)


@register_model
def mb2_bt_4(num_classes=4, **kwargs):
    return _model(num_classes=num_classes, bottleneck_ratio=4, **kwargs)