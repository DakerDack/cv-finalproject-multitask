"""Single-checkpoint, single-forward inference shared by the platform and export."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .data import CLASS_NAMES, input_tensor, letterbox, restore_mask
from .metrics import decode_detections
from .model import UnifiedMultiTaskNet

PALETTE = np.asarray([
    [0, 0, 0], [230, 25, 75], [60, 180, 75], [255, 225, 25],
    [0, 130, 200], [245, 130, 48], [145, 30, 180], [70, 220, 220],
    [240, 50, 230], [150, 105, 50], [90, 110, 210],
], dtype=np.uint8)


def checked_rgb(image):
    if image is None:
        raise ValueError('请先上传一张图像。')
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert('RGB'))
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] not in (3, 4) or min(image.shape[:2]) < 1:
        raise ValueError('需要非空的 RGB 或 RGBA 图像。')
    if image.dtype != np.uint8:
        raise ValueError('图像像素必须为 8 位整数；请使用 PNG 或 JPEG 文件。')
    return np.ascontiguousarray(image[:, :, :3])


def mask_to_polygons(native_mask):
    """Export native-pixel external contours; evaluate the round-trip loss separately.

    Polygon lists have no representation for holes. External contours fill holes,
    and isolated pixels/lines have no positive-area polygon and are omitted.
    No contour simplification or area threshold is applied to other components.
    """
    mask = np.asarray(native_mask)
    if mask.ndim != 2:
        raise ValueError('A native HxW class mask is required')
    records = []
    for category_id in range(1, 11):
        binary = np.asarray(mask == category_id, np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygons = []
        for contour in contours:
            points = contour.reshape(-1, 2)
            if len(points) >= 3 and cv2.contourArea(contour) > 0:
                polygons.append(points.astype(int).reshape(-1).tolist())
        if polygons:
            records.append({'category_id': category_id, 'segmentation': polygons})
    return records


def visualize_predictions(image, detections, native_mask):
    image = checked_rgb(image)
    det_image = Image.fromarray(image)
    draw = ImageDraw.Draw(det_image)
    try:
        font = ImageFont.truetype('arial.ttf', max(12, round(min(image.shape[:2]) / 40)))
    except OSError:
        font = ImageFont.load_default()
    for x1, y1, x2, y2, score, cls in detections:
        category_id = int(cls) + 1
        color = tuple(int(x) for x in PALETTE[category_id])
        draw.rectangle((float(x1), float(y1), float(x2), float(y2)), outline=color, width=2)
        text = f'{CLASS_NAMES[int(cls)]} {score:.3f}'
        tx, ty = float(x1), max(0., float(y1) - font.size - 5)
        bounds = draw.textbbox((tx, ty), text, font=font)
        draw.rectangle(bounds, fill=(255, 255, 255))
        draw.text((tx, ty), text, fill=(0, 0, 0), font=font)
    overlay = image.copy()
    foreground = native_mask > 0
    overlay[foreground] = np.rint(
        image[foreground] * .5 + PALETTE[native_mask[foreground]] * .5
    ).astype(np.uint8)
    return np.asarray(det_image), overlay


class JointPredictor:
    def __init__(self, checkpoint, device='auto'):
        path = Path(checkpoint).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'联合模型权重不存在：{path}')
        if device not in ('auto', 'cpu', 'cuda', 'cuda:0'):
            raise ValueError('设备请选择 auto、cpu 或 cuda。')
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise ValueError('CUDA 不可用，请切换 CPU。')
        self.device = torch.device('cuda:0' if device == 'auto' and torch.cuda.is_available()
                                   else ('cpu' if device == 'auto' else device))
        checkpoint_data = torch.load(path, map_location='cpu', weights_only=False)
        self.config = checkpoint_data['config']
        self.imgsz = int(self.config.get('imgsz', 384))
        self.temperature=float(self.config.get('classification_temperature',1.0))
        if not np.isfinite(self.temperature) or self.temperature<=0:
            raise ValueError('Classification temperature must be finite and positive')
        if self.config.get('model_type') == 'yolo_joint':
            from .yolo_postprocess import YOLOInferenceNet
            self.model = YOLOInferenceNet(self.config)
        else:
            self.model = UnifiedMultiTaskNet(
                pretrained=False, fpn_channels=int(self.config.get('fpn_channels', 96)),
                detector=self.config.get('detector', 'center'),
            )
        self.model.load_state_dict(checkpoint_data['model'], strict=True)
        self.model.to(self.device).eval()
        self.checkpoint = str(path)

    @torch.inference_mode()
    def predict(self, image, det_threshold=.25):
        image = checked_rgb(image)
        if not 0 <= det_threshold <= 1:
            raise ValueError('检测显示阈值必须位于 0 至 1。')
        processed, _, meta = letterbox(image, size=self.imgsz)
        tensor = input_tensor(processed).unsqueeze(0).to(self.device)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        outputs = self.model(tensor)  # One shared backbone invocation for all three tasks.
        scores = (outputs['classification'][0]/self.temperature).sigmoid().cpu().numpy()
        if self.config.get('model_type') == 'yolo_joint':
            from .yolo_joint import decode_yolo
            detections = decode_yolo(outputs['detection'], [meta], threshold=det_threshold)[0]
        else:
            detections = decode_detections(outputs['detection'], [meta], threshold=det_threshold)[0]
        resized_mask = outputs['segmentation'][0].argmax(0).cpu().numpy().astype(np.uint8)
        mask = restore_mask(resized_mask, meta)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        det_image, seg_image = visualize_predictions(image, detections, mask)
        return {
            'scores': scores, 'detections': detections, 'mask': mask,
            'detection_image': det_image, 'segmentation_image': seg_image,
            'elapsed_seconds': elapsed, 'device': str(self.device),
            'checkpoint': self.checkpoint, 'metadata': meta,
        }


def result_json(result):
    """User download metadata; course submissions are exported by their own script."""
    return {
        'checkpoint': result['checkpoint'], 'device': result['device'],
        'elapsed_seconds': result['elapsed_seconds'],
        'classification': [dict(category_id=i + 1, category=name, score=float(score))
                           for i, (name, score) in enumerate(zip(CLASS_NAMES, result['scores']))],
        'detection': [dict(category_id=int(row[5]) + 1,
                           category=CLASS_NAMES[int(row[5])], score=float(row[4]),
                           bbox=[float(row[0]), float(row[1]), float(row[2] - row[0]),
                                 float(row[3] - row[1])]) for row in result['detections']],
        'segmentation': mask_to_polygons(result['mask']),
        'coordinates': 'original image pixels',
    }
