"""CPU-only inference contract checks; synthetic weights are never delivery models."""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch

from src.inference import JointPredictor, checked_rgb, mask_to_polygons, result_json
from src.model import UnifiedMultiTaskNet


def main():
    torch.set_num_threads(2)
    for invalid in (None, np.zeros((0, 2, 3), np.uint8), np.zeros((4, 4), np.uint8)):
        try:
            checked_rgb(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid image accepted')
    mask = np.zeros((37, 61), np.uint8)
    mask[3:11, 4:20] = 1
    mask[14:20, 30:43] = 10
    rebuilt = np.zeros_like(mask)
    for record in mask_to_polygons(mask):
        for polygon in record['segmentation']:
            cv2.fillPoly(rebuilt, [np.asarray(polygon, np.int32).reshape(-1, 2)], record['category_id'])
    assert np.array_equal(mask, rebuilt), 'Rectangular mask polygon round-trip failed'
    temporary_root = Path('artifacts/tests').resolve()
    temporary = temporary_root / ('inference_' + uuid.uuid4().hex)
    temporary.mkdir(parents=True)
    path = temporary / 'random_contract_test.pt'
    try:
        torch.save({'model': UnifiedMultiTaskNet(pretrained=False).state_dict(),
                    'config': {'imgsz': 64, 'detector': 'center'}}, path)
        predictor = JointPredictor(path, 'cpu')
        calls = []
        hook = predictor.model.backbone.register_forward_hook(lambda *args: calls.append(1))
        result = predictor.predict(np.zeros((37, 61, 3), np.uint8), det_threshold=1.)
        hook.remove()
        assert len(calls) == 1, 'Inference invoked shared backbone more than once'
        assert result['mask'].shape == (37, 61)
        assert result['detection_image'].shape == (37, 61, 3)
        assert result['segmentation_image'].shape == (37, 61, 3)
        assert result['scores'].shape == (10,) and result['detections'].shape == (0, 6)
        assert len(result_json(result)['classification']) == 10
    finally:
        path.unlink(missing_ok=True)
        temporary.rmdir()
    try:
        JointPredictor('definitely_missing_joint.pt', 'cpu')
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('Missing checkpoint accepted')
    print('PASS: one shared forward, original-size outputs, polygon round-trip, invalid inputs, missing weights')


if __name__ == '__main__':
    main()
