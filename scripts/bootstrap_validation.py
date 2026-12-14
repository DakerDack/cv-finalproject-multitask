"""Paired image bootstrap of saved native validation outputs, never test images.

Within-image detection matching is cached. Resampling multiplicities weight each
matched prediction and each GT. No pixel/object independence is assumed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.metrics import box_iou_np, classification_ap, detection_ap50


class SavedEvaluation:
    def __init__(self, path):
        self.path = path
        self.rows = sorted(json.loads(path.read_text(encoding='utf-8')), key=lambda x: x['image_id'])
        self.ids = [r['image_id'] for r in self.rows]
        self.truth = np.array([r['class_targets'] for r in self.rows])
        self.scores = np.array([r['class_scores'] for r in self.rows])
        self.seg = {k: np.array([r['segmentation'][k] for r in self.rows], dtype=np.int64)
                    for k in ['class_tp', 'class_fp', 'class_fn']}
        self.det = []
        for c in range(10):
            values, correct, owners, n_gt = [], [], [], []
            for i, r in enumerate(self.rows):
                g = np.array(r['gt_boxes'], dtype=np.float32).reshape(-1, 4)
                g = g[np.array(r['gt_labels']) == c]
                n_gt.append(len(g)); used = np.zeros(len(g), dtype=bool)
                predictions = sorted([p for p in r['detections'] if int(p[5]) == c], key=lambda p: -p[4])
                for p in predictions:
                    hit = 0
                    if len(g):
                        overlaps = box_iou_np(np.array(p[:4], dtype=np.float32)[None], g)[0]
                        overlaps[used] = -1
                        j = int(overlaps.argmax())
                        if overlaps[j] >= .5:
                            used[j] = True; hit = 1
                    values.append(p[4]); correct.append(hit); owners.append(i)
            order = np.argsort(-np.array(values), kind='stable')
            self.det.append((np.array(correct)[order], np.array(owners, dtype=int)[order], np.array(n_gt)))

    def metrics(self, indices):
        cls = classification_ap(self.truth[indices], self.scores[indices])[1]
        counts = np.bincount(indices, minlength=len(self.rows))
        ap = []
        for hit, owner, gt in self.det:
            positive = gt @ counts
            if not positive:
                ap.append(np.nan); continue
            multiplicity = counts[owner]
            use = multiplicity > 0
            if not use.any():
                ap.append(0.); continue
            tp = np.cumsum(hit[use]*multiplicity[use])
            fp = np.cumsum((1-hit[use])*multiplicity[use])
            recall = tp/positive
            precision = np.maximum.accumulate((tp/np.maximum(1, tp+fp))[::-1])[::-1]
            where = np.searchsorted(recall, np.linspace(0, 1, 101), side='left')
            padded = np.r_[precision, 0.]
            ap.append(float(padded[where].mean()))
        tp = self.seg['class_tp'][indices].sum(0)
        union = tp+self.seg['class_fp'][indices].sum(0)+self.seg['class_fn'][indices].sum(0)
        iou = np.divide(tp, union, out=np.full(10, np.nan), where=union > 0)
        return np.array([cls, np.nanmean(ap), np.nanmean(iou)])


def check_cache(evaluation):
    """Compare cached results to explicit distinct-copy image resampling."""
    rng = np.random.default_rng(628)
    for indices in [np.arange(len(evaluation.rows)), *[rng.integers(len(evaluation.rows), size=len(evaluation.rows)) for _ in range(3)]]:
        predictions, truth = {}, {}
        # Canonical original-image order fixes stable confidence ties in both paths.
        for copy, index in enumerate(sorted(indices)):
            row = evaluation.rows[index]
            predictions[copy] = np.array(row['detections'], dtype=np.float32).reshape(-1, 6)
            truth[copy] = {'boxes': np.array(row['gt_boxes'], dtype=np.float32).reshape(-1, 4),
                           'labels': np.array(row['gt_labels'], dtype=int)}
        brute = detection_ap50(predictions, truth)[1]
        cached = evaluation.metrics(indices)[1]
        assert abs(brute-cached) < 1e-10, (brute, cached)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--candidate', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--samples', type=int, default=2000)
    p.add_argument('--seed', type=int, default=20261205)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new uncertainty output filename')
    base = SavedEvaluation(args.baseline)
    other = SavedEvaluation(args.candidate) if args.candidate else None
    assert len(base.ids) == 117 and len(set(base.ids)) == 117
    if other:
        assert base.ids == other.ids and np.array_equal(base.truth, other.truth)
        assert np.array_equal(base.seg['class_tp']+base.seg['class_fn'], other.seg['class_tp']+other.seg['class_fn'])
    check_cache(base)
    if other:
        check_cache(other)
    rng = np.random.default_rng(args.seed)
    draws, differences, missing, full_support = [], [], 0, []
    for _ in range(args.samples):
        idx = rng.integers(len(base.ids), size=len(base.ids))
        absent = bool((base.truth[idx].sum(0) == 0).any())
        missing += int(absent)
        full_support.append(not absent)
        value = base.metrics(idx)
        draws.append(value)
        if other:
            differences.append(other.metrics(idx)-value)
    quantiles = lambda values: np.quantile(values, [.025, .5, .975], axis=0).tolist()
    report = {'metrics_order': ['classification_Macro_mAP', 'detection_mAP50', 'foreground_mIoU'],
              'resampling_unit': '117 images, with replacement; paired across models; all instances/pixels within each image kept together',
              'seed': args.seed, 'samples': args.samples, 'baseline_point': base.metrics(np.arange(117)).tolist(),
              'baseline_percentiles_2.5_50_97.5': quantiles(draws),
              'complete_class_support_draws': sum(full_support),
              'baseline_complete_support_sensitivity_percentiles': quantiles(np.asarray(draws)[full_support]),
              'bootstrap_draws_missing_classification_GT_class': missing,
              'missing_class_rule': 'Same nan-excluded class mean as production metric; report missing-class draws rather than treating them as all-ten support.',
              'baseline_sha256': hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
              'cached_detection_verified_against_explicit_distinct_copy_resampling': True,
              'limitations': 'Conditional on this already-used development validation set and fixed checkpoint. Percentile intervals omit model-selection bias, new-training variability, geographic clustering and distribution shift; not hidden-test scores or confirmatory significance.'}
    if other:
        report.update({'candidate_point': other.metrics(np.arange(117)).tolist(),
                       'candidate_sha256': hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
                       'candidate_minus_baseline_percentiles_2.5_50_97.5': quantiles(differences),
                       'paired_difference_complete_support_sensitivity_percentiles': quantiles(np.asarray(differences)[full_support])})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
