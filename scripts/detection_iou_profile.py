"""Localization diagnostics from saved native predictions; no model or tuning."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.metrics import average_precision_101, box_iou_np, detection_ap50


def profile(records, threshold):
    scores = []
    for category in range(10):
        truth = {r['image_id']: np.asarray(r['gt_boxes'], np.float32).reshape(-1, 4)[np.asarray(r['gt_labels']) == category]
                 for r in records}
        seen = {iid: np.zeros(len(boxes), bool) for iid, boxes in truth.items()}
        ranked = sorted([(float(p[4]), r['image_id'], p[:4]) for r in records
                         for p in r['detections'] if int(p[5]) == category], key=lambda x: -x[0])
        confidences, correct = [], []
        for confidence, iid, box in ranked:
            matched = False
            if len(truth[iid]):
                iou = box_iou_np(np.asarray(box, np.float32)[None], truth[iid])[0]
                iou[seen[iid]] = -1
                index = int(iou.argmax())
                if iou[index] >= threshold:
                    matched = True; seen[iid][index] = True
            confidences.append(confidence); correct.append(int(matched))
        scores.append(average_precision_101(confidences, correct, sum(map(len, truth.values()))))
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    output = args.output or args.evaluation/'localization_profile.json'
    assert not output.exists(), 'Preserve previous diagnostics'
    rows = json.loads((args.evaluation/'validation_predictions_and_truth.json').read_text(encoding='utf-8'))
    metrics = json.loads((args.evaluation/'metrics.json').read_text(encoding='utf-8'))
    assert len(rows) == len({r['image_id'] for r in rows}) == 117
    pred = {r['image_id']: np.asarray(r['detections'], np.float32).reshape(-1, 6) for r in rows}
    gt = {r['image_id']: {'boxes': np.asarray(r['gt_boxes'], np.float32).reshape(-1, 4),
                         'labels': np.asarray(r['gt_labels'])} for r in rows}
    reference = detection_ap50(pred, gt)
    values = {f'{iou:.2f}': profile(rows, float(round(iou, 2))) for iou in np.arange(.5, .951, .05)}
    assert np.max(np.abs(np.asarray(values['0.50'])-reference[0])) < 1e-12
    assert abs(np.mean(values['0.50'])-metrics['detection_map50']) < 1e-10
    report = {'status': 'SAVED_PREDICTION_LOCALIZATION_DIAGNOSTIC', 'validation_images': 117,
              'class_AP_by_iou': values, 'macro_AP_by_iou': {k: float(np.mean(v)) for k, v in values.items()},
              'macro_AP50_95_local': float(np.mean(list(values.values()))),
              'AP50_matches_production_implementation': True,
              'limitations': 'Same saved candidates, native GT, 101-point greedy AP, max300/image. Supplementary local diagnostic; not official COCO evaluator, teacher hidden metric or new independent test. No thresholds or weights changed.'}
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ['macro_AP_by_iou', 'macro_AP50_95_local']}, indent=2))


if __name__ == '__main__':
    main()
