"""Count GT supervision coverage on actual fixed train/val targets; not mAP."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.data import UnifiedDataset, CLASS_NAMES
from src.fcos import make_anchors, match_targets


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a fresh audit filename')
    torch.set_num_threads(4)
    split_path = Path('artifacts/split_manifest.json')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    reports = []
    for size in [384, 512, 640]:
        shapes = [{'logits': torch.empty(1, 10, size//s, size//s), 'stride': s} for s in [4, 8, 16, 32]]
        anchors, counts = make_anchors(shapes)
        for subset in ['train', 'val']:
            dataset = UnifiedDataset('data', 'train', split[subset+'_ids'], imgsz=size)
            support = [[] for _ in range(10)]; missing = []
            level_positive = Counter()
            for i in range(len(dataset)):
                sample = dataset[i]
                boxes, labels = sample['boxes'], sample['labels']
                matches = match_targets(anchors, counts, [{'boxes': boxes}])[0]
                per_gt = torch.bincount(matches[matches >= 0], minlength=len(boxes))
                for index, n in enumerate(per_gt.tolist()):
                    c = int(labels[index]); support[c].append(n)
                    if not n:
                        missing.append({'image_id': sample['image_id'], 'category': CLASS_NAMES[c],
                                        'resized_xyxy': boxes[index].tolist()})
                cursor = 0
                for stride, count in zip([4, 8, 16, 32], counts):
                    level_positive[str(stride)] += int((matches[cursor:cursor+count] >= 0).sum())
                    cursor += count
            report = {'imgsz': size, 'subset': subset, 'images': len(dataset),
                      'GT': sum(map(len, support)), 'unassigned_GT': len(missing),
                      'unassigned_examples': missing, 'positive_points_by_stride': dict(level_positive),
                      'by_class': {CLASS_NAMES[c]: {'GT': len(n), 'unassigned': sum(v == 0 for v in n),
                                   'less_than_4_positive_points': sum(v < 4 for v in n),
                                   'median_positive_points': float(np.median(n)) if n else None}
                                   for c, n in enumerate(support)}}
            reports.append(report)
            print(f"Assignment {size} {subset}: {report['unassigned_GT']}/{report['GT']} GT unassigned", flush=True)
    args.output.write_text(json.dumps({'status': 'DIAGNOSTIC_ONLY', 'split_sha256': hashlib.sha256(split_path.read_bytes()).hexdigest(),
                                      'reports': reports, 'limitations': 'Ground-truth supervision coverage only, not trained prediction accuracy. No test inputs and no label, matcher or split changes.'}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
