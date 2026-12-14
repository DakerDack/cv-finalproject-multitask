"""Independent sklearn references and metric invariants for research results."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, confusion_matrix
from src.metrics import classification_ap, SegmentationConfusion, detection_ap50


def main():
    rng = np.random.default_rng(20261205)
    max_error = 0.
    for _ in range(200):
        y = rng.integers(0, 2, size=(117, 10))
        scores = np.round(rng.random((117, 10)), 2).astype(np.float32)
        ours, mean = classification_ap(y, scores)
        reference = average_precision_score(y, scores, average=None)
        error = float(np.max(np.abs(ours-reference))); max_error = max(max_error, error)
        assert error < 1e-12 and abs(mean-reference.mean()) < 1e-12
        permutation = rng.permutation(117)
        assert abs(classification_ap(y[permutation], scores[permutation])[1]-mean) < 1e-12
    for _ in range(50):
        gt = rng.integers(0, 11, size=(41, 37)); pred = rng.integers(0, 11, size=gt.shape)
        matrix = confusion_matrix(gt.ravel(), pred.ravel(), labels=np.arange(11))
        tp = np.diag(matrix)[1:]
        union = matrix.sum(0)[1:]+matrix.sum(1)[1:]-tp
        seg = SegmentationConfusion(); seg.add(pred, gt)
        assert np.allclose(seg.report()['class_iou'], tp/union)
        split = SegmentationConfusion(); split.add(pred[:20], gt[:20]); split.add(pred[20:], gt[20:])
        assert split.report() == seg.report()
    gt = {1: {'boxes': np.array([[0, 0, 20, 20]], np.float32), 'labels': np.array([0])}}
    perfect = {1: np.array([[0, 0, 20, 20, .9, 0]], np.float32)}
    duplicate = {1: np.array([[0, 0, 20, 20, .9, 0], [0, 0, 20, 20, .8, 0]], np.float32)}
    high_fp = {1: np.array([[100, 100, 120, 120, .99, 0], [0, 0, 20, 20, .9, 0]], np.float32)}
    assert detection_ap50(perfect, gt)[1] == 1.
    assert detection_ap50(duplicate, gt)[1] == 1.  # lower-ranked duplicate after full recall
    assert detection_ap50(high_fp, gt)[1] == .5
    print(json.dumps({'status': 'PASS', 'sklearn': sklearn.__version__,
                      'classification_random_tied_score_cases': 200,
                      'classification_max_absolute_AP_error': max_error,
                      'segmentation_independent_confusion_matrix_cases': 50,
                      'detection_analytic_ranking_cases': 3}, indent=2))


if __name__ == '__main__':
    main()
