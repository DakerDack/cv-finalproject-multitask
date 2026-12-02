"""One shared ResNet18 encoder, FPN and three *jointly trainable* heads.

All three task outputs are produced in a single forward call and can backpropagate
through the identical encoder weights. No independent trained models are assembled.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

NUM_FOREGROUND = 10
NUM_SEG_CLASSES = 11  # background + 10 foreground categories

class ConvBNRelu(nn.Sequential):
    def __init__(self, ins, outs, kernel_size=3):
        super().__init__(
            nn.Conv2d(ins, outs, kernel_size, padding=kernel_size//2, bias=False),
            nn.BatchNorm2d(outs),
            nn.ReLU(inplace=True),
        )

class SharedResNet18(nn.Module):
    """Produces C2, C3, C4, C5 of strides 4, 8, 16 and 32."""
    def __init__(self, pretrained: bool = False):
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = (
            base.layer1, base.layer2, base.layer3, base.layer4
        )
    def forward(self, x):
        c2 = self.layer1(self.stem(x))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5

class UnifiedMultiTaskNet(nn.Module):
    def __init__(self, pretrained: bool=False, fpn_channels: int=96, detector: str='center'):
        super().__init__()
        if detector not in ('center','fcos'):raise ValueError(f'Unknown detector: {detector}')
        self.detector=detector
        self.backbone = SharedResNet18(pretrained=pretrained)
        # Three spatial scales are shared within the detection and segmentation heads.
        self.lateral3 = nn.Conv2d(128, fpn_channels, 1)
        self.lateral4 = nn.Conv2d(256, fpn_channels, 1)
        self.lateral5 = nn.Conv2d(512, fpn_channels, 1)
        self.smooth3 = ConvBNRelu(fpn_channels, fpn_channels)
        self.smooth4 = ConvBNRelu(fpn_channels, fpn_channels)
        self.smooth5 = ConvBNRelu(fpn_channels, fpn_channels)

        self.class_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p=0.2),
            nn.Linear(512, NUM_FOREGROUND),
        )
        self.det_class = nn.ModuleList([
            nn.Sequential(ConvBNRelu(fpn_channels, fpn_channels),
                          nn.Conv2d(fpn_channels, NUM_FOREGROUND, 1))
            for _ in range(3)
        ])
        self.det_ltrb = nn.ModuleList([
            nn.Sequential(ConvBNRelu(fpn_channels, fpn_channels),
                          nn.Conv2d(fpn_channels, 4, 1))
            for _ in range(3)
        ])
        if detector=='fcos':
            from .fcos import FCOSDetectionHead
            del self.det_class,self.det_ltrb
            self.lateral2=nn.Conv2d(64,fpn_channels,1)
            self.smooth2=ConvBNRelu(fpn_channels,fpn_channels)
            self.fcos_head=FCOSDetectionHead(fpn_channels)
        # Skip connections preserve spatial structure at lower levels.
        self.seg_reduce = ConvBNRelu(fpn_channels + 64, 96)
        self.seg_refine = ConvBNRelu(96, 64)
        self.seg_logits = nn.Conv2d(64, NUM_SEG_CLASSES, 1)

    def forward(self, x):
        c2, c3, c4, c5 = self.backbone(x)
        p5 = self.smooth5(self.lateral5(c5))
        p4 = self.smooth4(self.lateral4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode='nearest'))
        p3 = self.smooth3(self.lateral3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode='nearest'))
        pyramid = (p3, p4, p5)
        # Anchor-free box distances are measured in units of feature-map stride.
        if self.detector=='fcos':
            p2=self.smooth2(self.lateral2(c2)+F.interpolate(p3,size=c2.shape[-2:],mode='nearest'))
            detection=self.fcos_head((p2,*pyramid))
        else:
            det_cls = [head(f) for head,f in zip(self.det_class,pyramid)]
            det_box = [F.softplus(head(f)) for head,f in zip(self.det_ltrb,pyramid)]
            detection=tuple({'logits':lc,'ltrb':lb} for lc,lb in zip(det_cls,det_box))
        seg = self.seg_reduce(torch.cat([
            F.interpolate(p3,size=c2.shape[-2:],mode='bilinear',align_corners=False), c2
        ], dim=1))
        seg = self.seg_refine(F.interpolate(seg, size=x.shape[-2:],mode='bilinear',align_corners=False))
        return {
            'classification': self.class_head(c5),
            'detection': detection,
            'segmentation': self.seg_logits(seg),
        }
