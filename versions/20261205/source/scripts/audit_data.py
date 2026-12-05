"""Read-only label, split, geometry and original-image integrity audit."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from src.data import (CLASS_NAMES, check_data, letterbox, rasterize_native,
                      rasterize_multilabel_native)


def audit(root, split_path, imgsz):
    train, images, test, test_images = check_data(root)
    manifest = json.loads(split_path.read_text(encoding='utf-8-sig'))
    tr, va = manifest['train_ids'], manifest['val_ids']
    assert len(tr) == len(set(tr)) and len(va) == len(set(va))
    assert set(tr).isdisjoint(va) and set(tr) | set(va) == set(images)
    assert set(images).isdisjoint(test_images)
    cls = {int(a['image_id']): set(a['category_ids'])
           for a in train['classification']['image_labels']}
    det = defaultdict(list)
    seg = defaultdict(list)
    issues = []
    for ann in train['detection']['annotations']:
        det[int(ann['image_id'])].append(ann)
    for ann in train['segmentation']['annotations']:
        seg[int(ann['image_id'])].append(ann)
    detector_geometry = Counter()
    geometry_examples = defaultdict(list)
    class_instances = {s: Counter() for s in ('train', 'val')}
    class_images = {s: Counter() for s in ('train', 'val')}
    class_pixels = {s: Counter() for s in ('train', 'val')}
    overlap_pixels = Counter()
    overlap_examples = []
    image_hashes = defaultdict(list)
    shape_counts = Counter()
    for dataset, records in [('train', images), ('test', test_images)]:
        for iid, info in records.items():
            path = root / dataset / info['file_name']
            payload = path.read_bytes()
            image_hashes[hashlib.sha256(payload).hexdigest()].append([dataset, iid])
            image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            assert image is not None, path
            h, w = image.shape[:2]
            assert (h, w) == (int(info['height']), int(info['width'])), path
            shape_counts[f'{w}x{h}'] += 1
            if dataset == 'test':
                continue  # no test inference, annotations or tuning.
            subset = 'train' if iid in set(tr) else 'val'
            box_classes = {int(a['category_id']) for a in det[iid]}
            region_classes = {int(a['category_id']) for a in seg[iid]}
            if not cls[iid] == box_classes == region_classes:
                issues.append({'image_id': iid, 'issue': 'task category-set mismatch'})
            for c in cls[iid]:
                class_images[subset][c] += 1
            _, _, meta = letterbox(image, size=imgsz)
            centers = Counter()
            for ann in det[iid]:
                category = int(ann['category_id'])
                x, y, bw, bh = map(float, ann['bbox'])
                assert category in range(1, 11) and all(map(math.isfinite, [x, y, bw, bh]))
                if x < 0 or y < 0 or bw <= 0 or bh <= 0 or x + bw > w + 1e-4 or y + bh > h + 1e-4:
                    issues.append({'image_id': iid, 'annotation_id': ann.get('id'), 'issue': 'bbox outside image/degenerate'})
                class_instances[subset][category] += 1
                sx, sy = meta['scale_x'], meta['scale_y']
                x0, y0 = x*sx+meta['pad_left'], y*sy+meta['pad_top']
                x1, y1 = (x+bw)*sx+meta['pad_left'], (y+bh)*sy+meta['pad_top']
                side = math.sqrt((x1-x0)*(y1-y0))
                level = 0 if side < 64 else (1 if side < 160 else 2)
                stride = (8, 16, 32)[level]
                col, row = int((x0+x1)/2/stride), int((y0+y1)/2/stride)
                key = (level, row, col)
                centers[key] += 1
                detector_geometry['instances'] += 1
                detector_geometry[f'level_{level}'] += 1
                if (x1-x0)*(y1-y0) < 32**2:
                    detector_geometry['small_area_lt_32_squared_input'] += 1
                gx, gy = (col+.5)*stride, (row+.5)*stride
                if not (x0 < gx < x1 and y0 < gy < y1):
                    detector_geometry['baseline_center_cell_outside_gt'] += 1
                    if len(geometry_examples['outside']) < 10:
                        geometry_examples['outside'].append({'image_id': iid, 'annotation_id': ann.get('id'), 'input_box': [x0, y0, x1, y1]})
            collisions = sum(v-1 for v in centers.values() if v > 1)
            detector_geometry['baseline_center_regression_collisions'] += collisions
            if collisions and len(geometry_examples['collisions']) < 10:
                geometry_examples['collisions'].append({'image_id': iid, 'unrepresentable_instances': collisions})
            for ann in seg[iid]:
                category = int(ann['category_id'])
                for polygon in ann['segmentation']:
                    coords = np.asarray(polygon, np.float32)
                    assert len(coords) >= 6 and len(coords) % 2 == 0 and np.isfinite(coords).all()
                    pts = coords.reshape(-1, 2)
                    if (pts < 0).any() or (pts[:, 0] > w).any() or (pts[:, 1] > h).any():
                        issues.append({'image_id': iid, 'annotation_id': ann.get('id'), 'issue': 'polygon outside image'})
            masks = rasterize_multilabel_native(info, seg[iid])
            overlap = int((masks.sum(0) > 1).sum())
            overlap_pixels[subset] += overlap
            if overlap:
                overlap_examples.append({'image_id': iid, 'subset': subset, 'cross_class_overlap_pixels': overlap})
            exclusive = rasterize_native(info, seg[iid])
            for c in range(1, 11):
                class_pixels[subset][c] += int(masks[c-1].sum())
                overlap_pixels[f'{subset}_class_pixels_lost_to_exclusive_canvas'] += int((masks[c-1].astype(bool) & (exclusive != c)).sum())
    duplicates = [v for v in image_hashes.values() if len(v) > 1]
    leakage = [g for g in duplicates if len({('test' if s == 'test' else 'train' if iid in tr else 'val') for s, iid in g}) > 1]
    assert not leakage, f'Identical file leakage across subsets: {leakage}'
    return {
        'status': 'PASS' if not issues else 'REVIEW',
        'data_root': str(root.resolve()), 'split_file': str(split_path.resolve()),
        'split_sha256': hashlib.sha256(split_path.read_bytes()).hexdigest(),
        'counts': {'train': len(tr), 'val': len(va), 'test': len(test_images),
                   'detection_instances': len(train['detection']['annotations']),
                   'segmentation_regions': len(train['segmentation']['annotations'])},
        'class_order': list(CLASS_NAMES),
        'class_distribution': {subset: {CLASS_NAMES[c-1]: {
            'images': class_images[subset][c], 'instances': class_instances[subset][c],
            'independent_gt_pixels': class_pixels[subset][c]} for c in range(1, 11)}
            for subset in ('train', 'val')},
        'image_shapes': dict(shape_counts), 'duplicate_image_files': duplicates,
        'cross_subset_identical_files': leakage, 'annotation_issues': issues,
        'cross_class_overlap': dict(overlap_pixels), 'overlap_examples': overlap_examples,
        'baseline_detection_geometry_imgsz': imgsz,
        'baseline_detection_geometry': dict(detector_geometry),
        'baseline_detection_geometry_examples': dict(geometry_examples),
        'test_usage': 'Only file integrity/shape/ID/hash checked; no model prediction, labels, tuning or scoring.',
    }


def audit_polygon_roundtrip(root, split_path):
    """Serializer check on validation GT masks, not a model performance result."""
    from src.inference import mask_to_polygons
    files, images, _, _ = check_data(root)
    split = json.loads(split_path.read_text(encoding='utf-8-sig'))
    regions = defaultdict(list)
    for ann in files['segmentation']['annotations']:
        regions[int(ann['image_id'])].append(ann)
    intersection = np.zeros(10, np.int64)
    union = np.zeros(10, np.int64)
    changed = np.zeros(10, np.int64)
    per_image = []
    for iid in split['val_ids']:
        mask = rasterize_native(images[iid], regions[iid])
        original = rasterize_multilabel_native(images[iid], regions[iid])
        exported = mask_to_polygons(mask)
        refill = rasterize_multilabel_native(images[iid], exported)
        intersection += (original & refill).sum((1, 2))
        union += (original | refill).sum((1, 2))
        delta = (original != refill).sum((1, 2))
        changed += delta
        per_image.append({'image_id': iid, 'changed_class_pixel_memberships': int(delta.sum()),
                          'exported_polygons': sum(len(a['segmentation']) for a in exported)})
    iou = np.divide(intersection, union, out=np.full(10, np.nan), where=union > 0)
    return {'source': '117 validation ground-truth masks; no model inference or test-image prediction',
            'purpose': 'Polygon exporter roundtrip test only; not model performance',
            'class_iou': iou.tolist(), 'miou': float(np.nanmean(iou)),
            'changed_class_pixel_memberships': changed.tolist(),
            'worst_images': sorted(per_image, key=lambda r: -r['changed_class_pixel_memberships'])[:10]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--split-file', type=Path, default=Path('artifacts/split_manifest.json'))
    parser.add_argument('--imgsz', type=int, default=384)
    parser.add_argument('--output', type=Path, default=Path('artifacts/data_audit.json'))
    parser.add_argument('--polygon-roundtrip', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Use a new audit filename: {args.output}')
    report = audit(args.data_root, args.split_file, args.imgsz)
    if args.polygon_roundtrip:
        report['polygon_roundtrip_on_validation_GT'] = audit_polygon_roundtrip(args.data_root, args.split_file)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k in ('status', 'counts', 'cross_class_overlap', 'baseline_detection_geometry')}, ensure_ascii=False, indent=2))
    print('Evidence:', args.output.resolve())
