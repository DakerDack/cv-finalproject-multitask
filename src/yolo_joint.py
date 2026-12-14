"""One shared YOLO11s feature network with three jointly trainable task heads.

Existing course detector weights may initialize the shared network/detection head.
Independent classification towers copy the detector class-tower initialization;
segmentation is new. All heads use the SAME forward features.
No separately trained classification/segmentation model is loaded or assembled.
"""
from __future__ import annotations
import copy
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
os.environ.setdefault('YOLO_CONFIG_DIR', str(Path(tempfile.gettempdir())/'cv_finalproject/ultralytics'))
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True, exist_ok=True)
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import batched_nms
from .data import CLASS_NAMES
from .losses import segmentation_loss
from .metrics import to_original_boxes
from .model import ConvBNRelu


class YOLOJointNet(nn.Module):
    def __init__(self, architecture=None, init_detector=None):
        super().__init__()
        if init_detector is not None:
            assert Path(init_detector).is_file(), 'Existing local weights only; no download'
            from ultralytics import YOLO
            self.encoder = YOLO(str(init_detector)).model
            assert tuple(self.encoder.names[i] for i in range(10)) == CLASS_NAMES
        else:
            from ultralytics.nn.tasks import DetectionModel
            assert isinstance(architecture, dict), 'Self-contained architecture required'
            self.encoder = DetectionModel(copy.deepcopy(architecture), ch=3, nc=10, verbose=False)
            self.encoder.names = dict(enumerate(CLASS_NAMES))
        self.architecture = copy.deepcopy(self.encoder.yaml)
        self.encoder.args = SimpleNamespace(box=7.5, cls=.5, dfl=1.5)
        self.encoder.requires_grad_(True)
        # The DFL integral projection is a mathematical constant, as in YOLO.
        self.encoder.model[-1].dfl.conv.weight.requires_grad_(False)
        assert not self.encoder.model[-1].end2end
        self.register_buffer('input_mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer('input_std', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
        self.class_head = copy.deepcopy(self.encoder.model[-1].cv3)
        self.seg_reduce = ConvBNRelu(256, 96)
        self.seg_refine = ConvBNRelu(96, 64)
        self.seg_logits = nn.Conv2d(64, 11, 1)
        self._features = {}
        self.encoder.model[2].register_forward_hook(self._capture_c2)
        self.encoder.model[16].register_forward_hook(self._capture_p3)

    @property
    def backbone(self):
        return self.encoder

    def _capture_c2(self, module, inputs, output):
        self._features['c2'] = output

    def _capture_p3(self, module, inputs, output):
        self._features['p3'] = output

    def forward(self, images):
        self._features.clear()
        detector = self.encoder((images*self.input_std+self.input_mean).clamp(0, 1))
        features = self._features
        c2, p3 = features['c2'], features['p3']
        assert (c2.shape[1], p3.shape[1]) == (128, 128)
        raw = detector[1] if isinstance(detector, tuple) else detector
        # Separate image-classification parameters receive image-level BCE.
        class_maps = [head(feature).flatten(2) for head, feature in zip(self.class_head, raw['feats'])]
        classification = torch.cat(class_maps, dim=2).amax(dim=2)
        segmentation = self.seg_reduce(torch.cat((F.interpolate(p3, size=c2.shape[-2:], mode='bilinear', align_corners=False), c2), dim=1))
        segmentation = self.seg_refine(F.interpolate(segmentation, size=images.shape[-2:], mode='bilinear', align_corners=False))
        return {'classification': classification, 'detection': detector,
                'segmentation': self.seg_logits(segmentation)}


def yolo_targets(batch, device):
    indices, labels, boxes = [], [], []
    height, width = batch['images'].shape[-2:]
    for index, target in enumerate(batch['targets']):
        xyxy = target['boxes'].to(device)
        center = (xyxy[:, :2]+xyxy[:, 2:])*.5
        wh = xyxy[:, 2:]-xyxy[:, :2]
        boxes.append(torch.cat((center, wh), dim=1)/xyxy.new_tensor([width, height, width, height]))
        indices.append(torch.full((len(xyxy),), index, device=device))
        labels.append(target['labels'].to(device).float())
    return {'batch_idx': torch.cat(indices), 'cls': torch.cat(labels), 'bboxes': torch.cat(boxes)}


class YOLOJointLoss(nn.Module):
    def __init__(self, net, weights=(1., 1., 1.)):
        super().__init__()
        from ultralytics.utils.loss import v8DetectionLoss
        assert min(weights) > 0
        self.weights = weights
        self.detector_loss = v8DetectionLoss(net.encoder)

    def forward(self, predictions, batch):
        device = predictions['classification'].device
        raw = predictions['detection']
        raw = raw[1] if isinstance(raw, tuple) else raw
        # DFL/IoU are computed in fp32 even when network features use AMP.
        with torch.autocast(device_type=device.type, enabled=False):
            raw32 = {k: [f.float() for f in v] if isinstance(v, list) else v.float() for k, v in raw.items()}
            det_vector, det_parts = self.detector_loss(raw32, yolo_targets(batch, device))
            loss_det = det_vector.sum()/len(batch['targets'])
        loss_cls = F.binary_cross_entropy_with_logits(predictions['classification'], batch['class_targets'].to(device))
        ce, dice = segmentation_loss(predictions['segmentation'], batch['masks'].to(device))
        loss_seg = ce+dice
        total = self.weights[0]*loss_cls+self.weights[1]*loss_det+self.weights[2]*loss_seg
        return total, {'classification': loss_cls, 'detection': loss_det, 'segmentation': loss_seg,
                       'det_box': det_parts['box_loss'], 'det_cls': det_parts['cls_loss'],
                       'det_dfl': det_parts['dfl_loss'], 'seg_ce': ce, 'seg_dice': dice}


@torch.no_grad()
def decode_yolo(detection, metas, threshold=.001, max_det=300, iou=.6):
    decoded = detection[0]
    assert decoded.ndim == 3 and decoded.shape[1] == 14
    results = []
    for prediction, meta in zip(decoded.float(), metas):
        values, labels = prediction[4:].max(0)
        chosen = values >= threshold
        xywh = prediction[:4, chosen].T
        boxes = torch.cat((xywh[:, :2]-xywh[:, 2:]*.5, xywh[:, :2]+xywh[:, 2:]*.5), dim=1)
        values, labels = values[chosen], labels[chosen]
        if not len(boxes):
            results.append(np.zeros((0, 6), np.float32)); continue
        keep = batched_nms(boxes, values, labels, iou)[:max_det]
        output = torch.cat((boxes[keep], values[keep, None], labels[keep, None]), dim=1).cpu().numpy().astype(np.float32)
        output[:, :4] = to_original_boxes(output[:, :4], meta)
        valid = (output[:, 2] > output[:, 0]) & (output[:, 3] > output[:, 1])
        results.append(output[valid])
    return results
