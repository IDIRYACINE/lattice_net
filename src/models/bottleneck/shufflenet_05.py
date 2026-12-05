import torch.nn as nn
try:
    from timm.models import register_model
except ImportError:
    from utility.registry import register_model

from torchvision.models import shufflenet_v2_x0_5,ShuffleNet_V2_X0_5_Weights

from .mobilenetv3 import _build_classifier

class ShuffleNetWrapper(nn.Module):
    def __init__(self,
                 num_classes=1000,
                 bottleneck_ratio=1,
                 cut_expansion=True,
                 nonlinear=False,
                 **kwargs):
        super(ShuffleNetWrapper, self).__init__()


        model = shufflenet_v2_x0_5(
            weights = ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1,
        )

        # FACTOR: cut_expansion (reduced vs full). See shufflenet_01 for the
        # rationale; conv5 is the final expansion conv. Note ShuffleNetV2 x0.5
        # and x1.0 both expand to 1024 at conv5. Default True = reduced (prior state).
        stages = [model.conv1, model.maxpool, model.stage2, model.stage3, model.stage4]
        if cut_expansion:
            self.backbone = nn.Sequential(*stages)
            last_conv_size = 192     # reduced: conv5 removed
        else:
            self.backbone = nn.Sequential(*stages, model.conv5)
            last_conv_size = 1024    # full: conv5 output (192->1024)

        self.last_conv =  nn.Identity()
        self.ria =  nn.Identity()#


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

        x= self.classifier(x)

        return x

def _model(num_classes=1000,bottleneck_ratio=1, **kwargs):
    model = ShuffleNetWrapper(
        num_classes=num_classes,
        bottleneck_ratio=bottleneck_ratio,
        weights=ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1,
        **kwargs
    )
    
    return model


@register_model
def shuff_05(num_classes=4, **kwargs):
    return _model(num_classes=num_classes,
                         **kwargs)


@register_model
def shuff_05_bt_2(num_classes=4, **kwargs):
    return _model(num_classes=num_classes,bottleneck_ratio=2,**kwargs)

@register_model
def shuff_05_bt_4(num_classes=4, **kwargs):
    return _model(num_classes=num_classes,bottleneck_ratio=4,**kwargs)