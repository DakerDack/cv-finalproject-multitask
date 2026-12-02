"""FCOS adapter for the shared FPN; no second backbone or pretrained detector.

The towers and focal/GIoU/centerness losses reuse torchvision's FCOSHead
(torchvision.models.detection.fcos). This file supplies the shared-model output
adapter, point matching for P2--P5, and native-coordinate decoding.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torchvision.models.detection.fcos import FCOSHead
from torchvision.models.detection._utils import BoxLinearCoder
from torchvision.ops import batched_nms


def _strides(predictions):
    defaults = (4, 8, 16, 32) if len(predictions) == 4 else (8, 16, 32)
    return [int(p.get('stride', s)) for p, s in zip(predictions, defaults)]


class FCOSDetectionHead(FCOSHead):
    """Two shared GN towers, ten foreground logits, ltrb and centerness."""
    def __init__(self, in_channels=96, num_classes=10, num_convs=2,
                 strides=(4, 8, 16, 32)):
        super().__init__(in_channels, 1, num_classes, num_convs)
        self.strides = tuple(strides)

    def forward(self, features):
        if len(features) != len(self.strides):
            raise ValueError('FCOS feature/stride counts differ')
        flat = super().forward(list(features))
        counts = [f.shape[-2] * f.shape[-1] for f in features]
        classes = flat['cls_logits'].split(counts, dim=1)
        boxes = flat['bbox_regression'].split(counts, dim=1)
        centers = flat['bbox_ctrness'].split(counts, dim=1)
        result = []
        for f, c, b, ctr, stride in zip(features, classes, boxes, centers, self.strides):
            n, _, h, w = f.shape
            result.append({'logits': c.transpose(1, 2).reshape(n, -1, h, w),
                           'ltrb': b.transpose(1, 2).reshape(n, 4, h, w),
                           'centerness': ctr.transpose(1, 2).reshape(n, 1, h, w),
                           'stride': stride})
        return tuple(result)


def make_anchors(predictions):
    """One stride-sized reference box per cell, centered at (cell+.5)*stride."""
    anchors = []
    sizes = []
    for head, stride in zip(predictions, _strides(predictions)):
        h, w = head['logits'].shape[-2:]
        y, x = torch.meshgrid(torch.arange(h, device=head['logits'].device),
                              torch.arange(w, device=head['logits'].device), indexing='ij')
        xy = torch.stack((x, y), dim=-1).reshape(-1, 2).float() * stride
        anchors.append(torch.cat((xy, xy + stride), dim=1))
        sizes.append(h * w)
    return torch.cat(anchors), sizes


@torch.no_grad()
def match_targets(anchors, counts, targets, center_radius=1.5):
    """FCOS center sampling, contiguous scale ranges, smallest-area tie break.

    Maximum edge distances are [0,32),[32,64),[64,128),[128,inf)
    for P2--P5. Three-level P3--P5 uses [0,64),[64,128),[128,inf).
    All eligible cells supervise an object, rather than one rounded center.
    """
    centers = (anchors[:, :2] + anchors[:, 2:]) * .5
    stride = anchors[:, 2] - anchors[:, 0]
    lower = stride * 4
    upper = stride * 8
    lower[:counts[0]] = 0
    upper[-counts[-1]:] = float('inf')
    matches = []
    for target in targets:
        boxes = target['boxes'].to(device=anchors.device, dtype=torch.float32)
        if not len(boxes):
            matches.append(torch.full((len(anchors),), -1, device=anchors.device, dtype=torch.long))
            continue
        xy = centers[:, None, :]
        distances = torch.cat((xy - boxes[None, :, :2], boxes[None, :, 2:] - xy), dim=-1)
        max_distance = distances.max(dim=-1).values
        inside = distances.min(dim=-1).values > 0
        gt_centers = (boxes[:, :2] + boxes[:, 2:]) * .5
        close = (xy - gt_centers[None]).abs().max(dim=-1).values < center_radius * stride[:, None]
        eligible = inside & close & (max_distance >= lower[:, None]) & (max_distance < upper[:, None])
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        candidates = areas[None].expand(len(anchors), -1).masked_fill(~eligible, float('inf'))
        minimum, indices = candidates.min(dim=1)
        indices[~torch.isfinite(minimum)] = -1
        matches.append(indices)
    return matches


class FCOSLoss(nn.Module):
    """Reuse torchvision FCOS loss implementation without constructing another head."""
    def __init__(self):
        super().__init__()
        self.box_coder = BoxLinearCoder(normalize_by_size=True)

    def forward(self, predictions, targets):
        outputs = {}
        for name, key in [('cls_logits', 'logits'), ('bbox_regression', 'ltrb'),
                          ('bbox_ctrness', 'centerness')]:
            outputs[name] = torch.cat([p[key].float().flatten(2).transpose(1, 2) for p in predictions], dim=1)
        anchors, counts = make_anchors(predictions)
        moved = [{'boxes': t['boxes'].to(anchors.device, dtype=torch.float32),
                  'labels': t['labels'].to(anchors.device)} for t in targets]
        matches = match_targets(anchors, counts, moved)
        # Explicit fp32 avoids half-precision overflow in pixel-coordinate GIoU.
        with torch.autocast(device_type=anchors.device.type, enabled=False):
            return FCOSHead.compute_loss(self, moved, outputs, [anchors] * len(targets), matches)


def fcos_loss(predictions, targets, device=None):
    """Returns classification, bbox_regression and bbox_ctrness loss tensors."""
    return FCOSLoss()(predictions, targets)


@torch.no_grad()
def decode_fcos(detection, metas, threshold=.05, max_det=300, top_k=500, iou=.6):
    """sqrt(class probability*centerness), class-aware NMS, original pixels."""
    from .metrics import to_original_boxes
    output = []
    for bi, meta in enumerate(metas):
        chunks = []
        for head, stride in zip(detection, _strides(detection)):
            scores = (head['logits'][bi].float().sigmoid() *
                      head['centerness'][bi].float().sigmoid()).sqrt()
            _, h, w = scores.shape
            values, indices = scores.flatten().topk(min(top_k, scores.numel()))
            chosen = values >= threshold
            values, indices = values[chosen], indices[chosen]
            if not len(indices):
                continue
            labels = indices // (h * w)
            rows, cols = (indices % (h * w)) // w, indices % w
            x, y = (cols.float() + .5) * stride, (rows.float() + .5) * stride
            d = head['ltrb'][bi, :, rows, cols].float() * stride
            boxes = torch.stack((x-d[0], y-d[1], x+d[2], y+d[3]), dim=1)
            boxes[:, 0::2].clamp_(0, w * stride)
            boxes[:, 1::2].clamp_(0, h * stride)
            chunks.append(torch.cat((boxes, values[:, None], labels[:, None]), dim=1))
        if not chunks:
            output.append(np.zeros((0, 6), dtype=np.float32))
            continue
        allp = torch.cat(chunks)
        keep = batched_nms(allp[:, :4], allp[:, 4], allp[:, 5].long(), iou)[:max_det]
        result = allp[keep].cpu().numpy().astype(np.float32)
        result[:, :4] = to_original_boxes(result[:, :4], meta)
        valid = (result[:, 2] > result[:, 0]) & (result[:, 3] > result[:, 1])
        output.append(result[valid])
    return output
