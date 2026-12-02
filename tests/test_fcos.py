"""CPU checks for FCOS multi-point matching, scale boundaries and NMS."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.fcos import FCOSDetectionHead, FCOSLoss, fcos_loss, make_anchors, match_targets, decode_fcos


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    head = FCOSDetectionHead(96)
    features = [torch.randn(2, 96, n, n, requires_grad=True) for n in (32, 16, 8, 4)]
    predictions = head(features)
    assert [p['logits'].shape for p in predictions] == [(2, 10, n, n) for n in (32, 16, 8, 4)]
    targets = [{'boxes': torch.tensor([[12., 12., 36., 36.], [72., 72., 120., 120.]]),
                'labels': torch.tensor([0, 9])},
               {'boxes': torch.empty(0, 4), 'labels': torch.empty(0, dtype=torch.long)}]
    anchors, counts = make_anchors(predictions)
    matched = match_targets(anchors, counts, targets)
    assert (matched[0] == 0).sum() > 1, 'small target must supervise multiple cells'
    assert (matched[0] == 1).sum() > 1, 'second instance must remain assigned'
    assert (matched[1] == -1).all(), 'empty image must have only background'
    assert (matched[0][counts[0]:] == -1).all(), 'these small boxes belong on P2'
    # Overlap tie goes to the smaller-area object.
    overlap = [{'boxes': torch.tensor([[8., 8., 48., 48.], [12., 12., 28., 28.]]),
                'labels': torch.tensor([0, 1])}]
    chosen = match_targets(anchors, counts, overlap)[0]
    nearest = ((anchors[:, :2] + anchors[:, 2:]) * .5 - torch.tensor([18., 18.])).abs().sum(1).argmin()
    assert chosen[nearest] == 1
    # Exact size boundaries have no gap: all scales cover distance=32 or 64.
    for box in ([0., 0., 64., 64.], [0., 0., 128., 128.], [0., 0., 128., 96.]):
        assert (match_targets(anchors, counts, [{'boxes': torch.tensor([box])}])[0] >= 0).any()
    losses = fcos_loss(predictions, targets)
    assert set(losses) == {'classification', 'bbox_regression', 'bbox_ctrness'}
    assert all(torch.isfinite(loss) for loss in losses.values())
    sum(losses.values()).backward()
    assert features[0].grad is not None and features[0].grad.abs().sum() > 0
    half_predictions = [{k: v.detach().half() if isinstance(v, torch.Tensor) else v
                         for k, v in p.items()} for p in predictions]
    with torch.autocast('cpu', dtype=torch.bfloat16):
        half_losses = fcos_loss(half_predictions, targets)
    assert all(loss.dtype == torch.float32 and torch.isfinite(loss) for loss in half_losses.values())
    # Known exact boxes must have zero GIoU loss after flattening/stride scaling.
    exact = [{k: v.detach().clone() if isinstance(v, torch.Tensor) else v
              for k, v in p.items()} for p in predictions]
    coded = FCOSLoss().box_coder.encode(anchors, targets[0]['boxes'][matched[0].clamp_min(0)])
    offset = 0
    for p, count in zip(exact, counts):
        h, w = p['ltrb'].shape[-2:]
        p['ltrb'][0] = coded[offset:offset+count].T.reshape(4, h, w).clamp_min(0)
        offset += count
    assert fcos_loss(exact, targets)['bbox_regression'].item() < 1e-5
    print('PASS: output shapes, multi-point/small-target assignment, multi-instance, empty targets, scale boundaries, finite loss/backprop')
    print('PASS: float16 predictions inside autocast compute focal/GIoU/centerness losses in finite float32')
    print('PASS: exact assigned boxes yield zero GIoU after level flattening and stride normalization')

    # Two same-class cells decode the same box; another class survives NMS.
    logits = torch.full((1, 10, 8, 8), -30.)
    ltrb = torch.ones(1, 4, 8, 8)
    ctr = torch.full((1, 1, 8, 8), -30.)
    for row, col in ((3, 3), (3, 4)):
        x, y = (col+.5)*4, (row+.5)*4
        logits[0, 0, row, col] = 20.
        ctr[0, 0, row, col] = 20.
        ltrb[0, :, row, col] = torch.tensor([(x-8)/4, (y-8)/4, (24-x)/4, (24-y)/4])
    logits[0, 1, 3, 3] = 20.
    detection = ({'logits': logits, 'ltrb': ltrb, 'centerness': ctr, 'stride': 4},)
    meta = {'width': 64, 'height': 64, 'scale_x': .5, 'scale_y': .5, 'pad_left': 0, 'pad_top': 0}
    result = decode_fcos(detection, [meta], threshold=.5)[0]
    assert len(result) == 2 and set(result[:, 5]) == {0., 1.}
    np.testing.assert_allclose(result[:, :4], [[16., 16., 48., 48.]] * 2)
    assert len(decode_fcos(detection, [meta], threshold=1.1)[0]) == 0
    print('PASS: stride4 decoding, original-coordinate inversion, same-class NMS, class preservation, empty predictions')


def audit_training_assignment(data_root, split_file, imgsz, output):
    """Audit labels only: assignment coverage is not model validation accuracy."""
    import collections
    import hashlib
    import json
    import math
    from src.data import CLASS_NAMES, read_annotations
    files, images = read_annotations(Path(data_root), 'train')
    split_bytes = Path(split_file).read_bytes()
    ids = json.loads(split_bytes)['train_ids']
    annotations = collections.defaultdict(list)
    for a in files['detection']['annotations']:
        annotations[a['image_id']].append(a)
    samples = []
    for iid in ids:
        im = images[iid]
        scale = min(imgsz/im['width'], imgsz/im['height'])
        nw, nh = round(im['width']*scale), round(im['height']*scale)
        sx, sy = nw/im['width'], nh/im['height']
        px, py = (imgsz-nw)//2, (imgsz-nh)//2
        boxes, labels = [], []
        for a in annotations[iid]:
            x, y, w, h = a['bbox']
            box = [x*sx+px, y*sy+py, (x+w)*sx+px, (y+h)*sy+py]
            boxes.append(np.clip(box, 0, imgsz).tolist())
            labels.append(a['category_id']-1)
        samples.append((iid, torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), labels))
    total = sum(len(boxes) for _, boxes, _ in samples)
    tiny = sum(int((((boxes[:, 2:]-boxes[:, :2]).prod(1)) < 32**2).sum()) for _, boxes, _ in samples)
    report = {'purpose': 'Training-label assignment coverage; NOT detection accuracy or validation metrics',
              'split_file': str(split_file), 'split_sha256': hashlib.sha256(split_bytes).hexdigest(),
              'imgsz': imgsz, 'train_images': len(ids), 'train_objects': total,
              'tiny_definition': 'box area after letterbox < 32^2 pixels', 'tiny_objects': tiny,
              'fcos': {}}
    for strides in ((8, 16, 32), (4, 8, 16, 32)):
        predictions = [{'logits': torch.zeros(1, 10, imgsz//s, imgsz//s), 'stride': s} for s in strides]
        anchors, counts = make_anchors(predictions)
        unassigned = []
        positive_counts = []
        for iid, boxes, labels in samples:
            matches = match_targets(anchors, counts, [{'boxes': boxes}])[0]
            assigned_counts = torch.bincount(matches[matches >= 0], minlength=len(boxes))
            positive_counts.extend(assigned_counts.tolist())
            for index in (assigned_counts == 0).nonzero().flatten().tolist():
                unassigned.append({'image_id': iid, 'box_index': index, 'class': CLASS_NAMES[labels[index]],
                                   'bbox_xyxy_letterboxed': boxes[index].tolist()})
        report['fcos'][str(strides)] = {'covered_objects': total-len(unassigned),
            'unassigned_count': len(unassigned), 'unassigned': unassigned,
            'unassigned_tiny_count': sum((u['bbox_xyxy_letterboxed'][2]-u['bbox_xyxy_letterboxed'][0]) *
                                        (u['bbox_xyxy_letterboxed'][3]-u['bbox_xyxy_letterboxed'][1]) < 32**2 for u in unassigned),
            'positive_points': sum(positive_counts), 'points_per_object_min': min(positive_counts),
            'points_per_object_median': float(np.median(positive_counts)),
            'points_per_object_mean': float(np.mean(positive_counts))}
    outside, collisions = [], []
    for iid, boxes, labels in samples:
        kept = {}
        for index, box in enumerate(boxes.tolist()):
            x0, y0, x1, y1 = box
            area = (x1-x0)*(y1-y0)
            side = math.sqrt(area)
            stride = 8 if side < 64 else (16 if side < 160 else 32)
            col, row = int((x0+x1)*.5/stride), int((y0+y1)*.5/stride)
            gx, gy = (col+.5)*stride, (row+.5)*stride
            if not (x0 <= gx <= x1 and y0 <= gy <= y1):
                outside.append({'image_id': iid, 'box_index': index, 'class': CLASS_NAMES[labels[index]],
                                'bbox_xyxy_letterboxed': box, 'cell_center': [gx, gy]})
            key = (stride, row, col)
            if key in kept:
                collisions.append({'image_id': iid, 'box_indices': [kept[key], index], 'cell': list(key)})
            kept[key] = index
    report['center_baseline'] = {'external_cell_centers_count': len(outside), 'external_cell_centers': outside,
        'regression_cell_collision_count': len(collisions), 'regression_cell_collisions': collisions,
        'note': 'External cells force negative true ltrb distances; baseline clamps these to 1e-3. This is an expressibility issue, not absence of classification supervision.'}
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('fcos', 'center_baseline')}, ensure_ascii=False))
    for name, values in report['fcos'].items():
        print('FCOS', name, {k: v for k, v in values.items() if k != 'unassigned'})
    print('Center external cell centers:', len(outside), 'regression collisions:', len(collisions))
    print('Audit saved:', output)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--split-file', default='artifacts/split_manifest.json')
    parser.add_argument('--imgsz', type=int, default=384)
    parser.add_argument('--output', default='artifacts/fcos_train_assignment_384.json')
    args = parser.parse_args()
    main()
    if args.audit:
        audit_training_assignment(args.data_root, args.split_file, args.imgsz, args.output)
