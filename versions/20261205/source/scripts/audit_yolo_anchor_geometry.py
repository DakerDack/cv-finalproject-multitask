"""Potential TAL anchor coverage from GT geometry; no predictions or performance."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.data import CLASS_NAMES, read_annotations, native_detection_target
from collections import defaultdict


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); assert not args.output.exists()
    split = json.loads(Path('artifacts/split_manifest.json').read_text(encoding='utf-8'))
    annotations, images = read_annotations('data', 'train'); by_image = defaultdict(list)
    for a in annotations['detection']['annotations']: by_image[a['image_id']].append(a)
    grids = []
    for stride in [8, 16, 32]:
        y, x = np.meshgrid((np.arange(640//stride)+.5)*stride, (np.arange(640//stride)+.5)*stride, indexing='ij')
        grids.append(np.stack([x.flatten(), y.flatten()], 1))
    anchors = np.concatenate(grids).astype(np.float32)
    result = {}
    for subset in ['train', 'val']:
        missing = []; counts = np.zeros(10, int); zero = np.zeros(10, int); minimum = [None]*10
        for iid in split[subset+'_ids']:
            info = images[iid]; w, h = info['width'], info['height']; ratio = min(640/w, 640/h)
            rw, rh = int(round(w*ratio)), int(round(h*ratio))
            # Same rounded per-axis scale/letterbox used by UnifiedDataset.
            gt = native_detection_target(by_image[iid]); boxes = gt['boxes'].copy()
            boxes[:, [0, 2]] = boxes[:, [0, 2]]*(rw/w)+(640-rw)//2
            boxes[:, [1, 3]] = boxes[:, [1, 3]]*(rh/h)+(640-rh)//2
            inside = ((anchors[None] > boxes[:, None, :2]+1e-9) & (anchors[None] < boxes[:, None, 2:]-1e-9)).all(2).sum(1)
            for index, (category, available) in enumerate(zip(gt['labels'], inside)):
                counts[category] += 1
                minimum[category] = int(available) if minimum[category] is None else min(minimum[category], int(available))
                if not available:
                    zero[category] += 1; missing.append({'image_id': iid, 'GT_index': index, 'class': CLASS_NAMES[category], 'canvas_box': boxes[index].tolist()})
        result[subset] = {'GT_count': counts.tolist(), 'no_inside_anchor_count': zero.tolist(),
                          'minimum_inside_anchor_count_by_class': minimum, 'missing': missing}
    report = {'status': 'GEOMETRY_AUDIT_ONLY', 'imgsz': 640, 'strides': [8, 16, 32],
              'anchor_points': len(anchors), 'subsets': result,
              'limitations': 'Counts potential centers strictly inside GT, matching TAL geometric eligibility. Does not prove nonzero final positives after prediction-dependent top-k/conflict resolution, and is not an accuracy metric. No model, new data, optimizer or test images.'}
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({s: {'GT': sum(d['GT_count']), 'zero': sum(d['no_inside_anchor_count']), 'missing': d['missing']} for s, d in result.items()}, indent=2))


if __name__ == '__main__': main()
