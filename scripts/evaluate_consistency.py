"""Predeclared image-classification prior on saved detection candidates."""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.metrics import detection_ap50


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = json.loads(args.evaluation.read_text(encoding='utf-8'))
    assert len(rows) == 117
    truth = {r['image_id']: {'boxes': np.array(r['gt_boxes'], np.float32).reshape(-1, 4),
                            'labels': np.array(r['gt_labels'], dtype=int)} for r in rows}
    results = []
    for alpha in [0., .25, .5, 1.]:
        predictions = {}; changed = copy.deepcopy(rows)
        for r, target in zip(rows, changed):
            logits = np.array(r['classification_logits'], dtype=np.float64)
            image_prior = 1/(1+np.exp(-logits))
            det = np.array(r['detections'], np.float32).reshape(-1, 6).copy()
            det[:, 4] *= image_prior[det[:, 5].astype(int)]**alpha
            det = det[det[:, 4] >= .001]
            predictions[r['image_id']] = det
            target['detections'] = det.tolist()
        ap, mean, counts = detection_ap50(predictions, truth)
        results.append({'alpha': alpha, 'detection_map50': mean, 'class_AP50': ap,
                        'GT_count': counts, 'retained_detections': sum(map(len, predictions.values()))})
        # This is a derived development prediction, never an official/test export.
        (args.output/f'alpha_{alpha:g}_development_predictions.json').write_text(json.dumps(changed, ensure_ascii=False), encoding='utf-8')
    report = {'status': 'EXPLORATORY_SAVED_CANDIDATES_ONLY', 'results': results,
              'classification_temperature_for_prior': 1,
              'limitations': 'No test data. Selected original candidates were already top-k/NMS/max300 filtered. Hyperparameter selection on reused development validation is exploratory; scores are not probability-calibrated. Classification/segmentation outputs unchanged. No claim of training improvement.'}
    (args.output/'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
