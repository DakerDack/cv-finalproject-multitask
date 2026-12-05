"""Small CPU regression checks for native-coordinate evaluation.

Run: python tests/test_metrics.py
Synthetic cases verify metric definitions; they are not experiment results.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.data import (letterbox, restore_mask, rasterize_multilabel_native,
                      native_detection_target)
from src.metrics import (SegmentationConfusion, average_precision_101,
                         box_iou_np, classification_ap, decode_detections,
                         detection_ap50, to_original_boxes)


def test_classification():
    truth = np.zeros((4, 10), np.int32)
    truth[:, 0] = [1, 0, 1, 0]
    scores = np.zeros((4, 10), np.float32)
    scores[:, 0] = [0.9, 0.8, 0.7, 0.6]
    ap, mean = classification_ap(truth, scores)
    assert np.isclose(ap[0], (1 + 2/3)/2)
    assert np.isclose(mean, ap[0]) and np.isnan(ap[1])
    scores[:, 0] = 0.5
    assert np.isclose(classification_ap(truth, scores)[0][0], 0.5)


def test_detection_matching():
    gt = {1: {'boxes': np.array([[0, 0, 10, 10], [20, 0, 30, 10]]),
              'labels': np.array([0, 0])}}
    # Duplicate cannot claim the first GT twice; wrong image is a false positive.
    preds = {1: np.array([[0, 0, 10, 10, .9, 0], [0, 0, 10, 10, .8, 0],
                          [20, 0, 30, 10, .7, 0], [0, 0, 10, 10, .95, 1]]),
             2: np.array([[0, 0, 10, 10, .6, 0]])}
    ap, mean, count = detection_ap50(preds, gt)
    assert count == [2] + [0] * 9
    assert np.isclose(ap[0], (51 + 50 * (2/3)) / 101)
    assert np.isclose(mean, ap[0]) and np.isnan(ap[1])
    assert np.isclose(average_precision_101([.9], [1], 2), 51/101)
    assert average_precision_101([], [], 2) == 0
    assert np.isnan(average_precision_101([], [], 0))
    # IoU exactly 0.5 is a match; continuous coordinates use no extra +1 pixel.
    p = {1: np.array([[0, 0, 5, 10, .9, 0]])}
    g = {1: {'boxes': np.array([[0, 0, 10, 10]]), 'labels': np.array([0])}}
    assert detection_ap50(p, g)[1] == 1
    assert box_iou_np(np.array([[0, 0, 5, 10]]), g[1]['boxes'])[0, 0] == .5
    assert box_iou_np(np.zeros((0, 4)), g[1]['boxes']).shape == (0, 1)


def test_native_coordinates():
    image = np.zeros((101, 203, 3), np.uint8)
    gt = np.full((101, 203), 4, np.uint8)
    _, mask, meta = letterbox(image, gt, 384)
    boxes = np.array([[0, 0, 203, 101], [1.2, 5.3, 25.4, 60.1]], np.float32)
    scaled = boxes.copy()
    scaled[:, [0, 2]] = scaled[:, [0, 2]] * meta['scale_x'] + meta['pad_left']
    scaled[:, [1, 3]] = scaled[:, [1, 3]] * meta['scale_y'] + meta['pad_top']
    assert np.allclose(to_original_boxes(scaled, meta), boxes, atol=1e-5)
    assert np.array_equal(restore_mask(mask, meta), gt)
    assert 255 in mask  # padding is excluded from segmentation training.


def test_native_detection_ground_truth():
    annotation = {'bbox': [10, 20, 16, 64], 'category_id': 2}
    target = native_detection_target([annotation])
    assert np.array_equal(target['boxes'], [[10, 20, 26, 84]])
    assert target['boxes'].dtype == np.float32
    assert target['labels'].tolist() == [1]
    assert annotation['bbox'] == [10, 20, 16, 64]
    # Native XYWH comes straight from annotations; no image scale/pad exists here.
    empty = native_detection_target([])
    assert empty['boxes'].shape == (0, 4) and empty['labels'].shape == (0,)


def test_segmentation_global():
    metric = SegmentationConfusion()
    metric.add(np.ones((1, 1), np.uint8), np.ones((1, 1), np.uint8))
    metric.add(np.zeros((3, 3), np.uint8), np.ones((3, 3), np.uint8))
    report = metric.report()
    assert np.isclose(report['class_iou'][0], .1)  # not per-image mean .5
    assert report['valid_foreground_classes'] == 1
    metric.add(np.array([[2]], np.uint8), np.array([[0]], np.uint8))
    report = metric.report()
    assert report['class_iou'][1] == 0  # predicted-only class participates.
    assert np.isclose(report['miou'], .05)
    assert report['class_tp'][0] == 1 and report['class_fn'][0] == 9
    assert report['class_fp'][1] == 1


def test_segmentation_overlapping_truth():
    annotations = [
        {'category_id': 1, 'segmentation': [[0, 0, 2, 0, 2, 2, 0, 2]]},
        {'category_id': 2, 'segmentation': [[1, 1, 3, 1, 3, 3, 1, 3]]},
    ]
    gt = rasterize_multilabel_native({'width': 4, 'height': 4}, annotations)
    assert gt.shape == (10, 4, 4) and gt.dtype == bool
    assert gt[0].sum() == 9 and gt[1].sum() == 9
    assert (gt[0] & gt[1]).sum() == 4
    metric = SegmentationConfusion()
    pred = np.zeros((4, 4), np.uint8)
    pred[gt[0]] = 1
    pred[gt[1]] = 2
    metric.add(pred, gt)
    report = metric.report()
    assert report['gt_pixels'][:2] == [9, 9]
    assert report['class_tp'][:2] == [5, 9]
    assert report['class_fn'][:2] == [4, 0]


def test_decode_and_class_nms():
    logits = torch.full((1, 10, 4, 4), -100.)
    ltrb = torch.ones((1, 4, 4, 4))
    # Duplicate boxes of one class suppress, same box of another class remains.
    logits[0, 0, 1, 1] = 8.
    logits[0, 0, 1, 2] = 7.
    logits[0, 1, 1, 1] = 6.
    ltrb[0, :, 1, 1] = torch.tensor([1, 1, 2, 1])
    ltrb[0, :, 1, 2] = torch.tensor([2, 1, 1, 1])
    meta = {'width': 32, 'height': 32, 'pad_left': 0, 'pad_top': 0,
            'scale_x': 1, 'scale_y': 1}
    pred = [{'logits': logits, 'ltrb': ltrb}]
    result = decode_detections(pred, [meta], threshold=.5)[0]
    assert result.shape == (2, 6), result
    assert set(result[:, 5]) == {0, 1}
    assert np.allclose(result[:, :4], [[4, 4, 28, 20]] * 2)
    assert decode_detections(pred, [meta], threshold=1)[0].shape == (0, 6)


def test_independent_detection_details():
    from scripts.evaluate import detection_details
    gt = {1: {'boxes': np.array([[0, 0, 10, 10], [20, 0, 30, 10]]),
              'labels': np.array([0, 0])}}
    p = {1: np.array([[0, 0, 10, 10, .9, 0], [0, 0, 10, 10, .8, 0],
                     [20, 0, 30, 10, .2, 0]])}
    classes, images = detection_details(p, gt)
    assert classes[0]['AP50'] == detection_ap50(p, gt)[0][0]
    assert classes[0]['TP'] == 1 and classes[0]['FP'] == 1 and classes[0]['FN'] == 1
    assert images[1] == {'TP': 1, 'FP': 1, 'FN': 1}


def test_export_numeric_format():
    import json
    from scripts.export_predictions import serialize_predictions
    cls = serialize_predictions([{'image_id': 5, 'scores': [.01] * 9 + [1.]}], 'classification')
    assert '0.010' in cls and '1.000' in cls and '"0.010"' not in cls
    assert json.loads(cls)[0]['scores'] == [.01] * 9 + [1.]
    det = serialize_predictions([{'image_id': 5, 'category_id': 1,
                                   'bbox': [0., 1., .0001, 2.], 'score': .5}], 'detection')
    assert '0.500' in det and json.loads(det)[0]['bbox'][2] > 0
    assert serialize_predictions([], 'segmentation').strip() == '[]'


if __name__ == '__main__':
    checks = [test_classification, test_detection_matching,
              test_native_coordinates, test_native_detection_ground_truth, test_segmentation_global,
              test_segmentation_overlapping_truth,
              test_decode_and_class_nms, test_independent_detection_details,
              test_export_numeric_format]
    for check in checks:
        check()
        print(f'PASS: {check.__name__}')
    print(f'PASS: {len(checks)} CPU evaluation regression groups')
