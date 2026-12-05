"""CPU checks for error-category conservation and exact native-area boundaries."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_errors import AREA_BINS, area_bin, match_image


def test_exact_native_area_boundaries():
    assert area_bin(1023) == AREA_BINS[0]
    assert area_bin(1024) == AREA_BINS[1]
    assert area_bin(9215) == AREA_BINS[1]
    assert area_bin(9216) == AREA_BINS[2]
    # These restored FP32 boxes imply areas just below the true boundaries.
    # Matching/diagnostics must nevertheless use the saved exact original area.
    record = {'image_id': 999, 'gt_boxes': [[0, 0, 31.99999, 32], [0, 0, 95.99999, 96]],
              'gt_labels': [0, 0], 'gt_native_bbox_areas': [1024, 9216], 'detections': []}
    _, areas, _ = match_image(record)
    assert areas[AREA_BINS[0]]['GT'] == 0
    assert areas[AREA_BINS[1]]['GT'] == 1 and areas[AREA_BINS[2]]['GT'] == 1


def test_disjoint_fn_categories():
    record = {'image_id': 999,
              'gt_boxes': [[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10],
                           [60, 0, 70, 10], [80, 0, 90, 10], [100, 0, 110, 10], [100, 0, 110, 10]],
              'gt_labels': [0, 0, 1, 2, 3, 4, 4], 'gt_native_bbox_areas': [100]*7,
              'detections': [[0, 0, 10, 10, .9, 0], [20, 0, 30, 10, .2, 0],
                             [40, 0, 50, 10, .9, 5], [60, 0, 65, 8, .8, 2], [100, 0, 110, 10, .9, 4]]}
    classes, areas, missed = match_image(record)
    assert len(missed) == len({row['candidate_explanation'] for row in missed}) == 5
    assert sum(c['TP'] for c in classes.values()) == 2
    assert sum(c['FP'] for c in classes.values()) == 2
    assert sum(c['FN'] for c in classes.values()) == 5
    assert areas[AREA_BINS[0]] == {'TP': 2, 'FN': 5, 'GT': 7}


if __name__ == '__main__':
    test_exact_native_area_boundaries()
    print('PASS: original area 1024 is medium; 9216 is large despite restored FP32 box drift')
    test_disjoint_fn_categories()
    print('PASS: one-to-one TP/FP/FN conservation and disjoint candidate explanations')
