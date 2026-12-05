"""Re-evaluate an existing independent detector on identical native GT.

This is a separately labelled historical baseline, never a deployment component.
No training, weight downloads, test images or writes into its original project.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from src.data import CLASS_NAMES, native_detection_target, read_annotations
from src.metrics import detection_ap50


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--source-split', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert args.checkpoint.is_file(), 'Existing checkpoint required; never download'
    split = json.loads(Path('artifacts/split_manifest.json').read_text(encoding='utf-8'))
    old = json.loads(args.source_split.read_text(encoding='utf-8'))
    assert set(old['val_ids']) == set(split['val_ids']) and set(old['train_ids']) == set(split['train_ids'])
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['YOLO_CONFIG_DIR'] = str((args.output/'ultralytics_config').resolve())
    from ultralytics import YOLO
    import ultralytics
    torch.set_num_threads(4)
    model = YOLO(str(args.checkpoint))
    assert tuple(model.names[i] for i in range(10)) == CLASS_NAMES
    annotations, images = read_annotations('data', 'train')
    by_id = {i: [] for i in split['val_ids']}
    for row in annotations['detection']['annotations']:
        if row['image_id'] in by_id:
            by_id[row['image_id']].append(row)
    truth = {i: native_detection_target(by_id[i]) for i in split['val_ids']}
    predictions = {}; records = []
    for start in range(0, 117, 4):
        ids = sorted(split['val_ids'])[start:start+4]
        inputs = [cv2.imread(str(Path('data/train')/images[i]['file_name'])) for i in ids]
        output = model.predict(inputs, imgsz=640, conf=.001, iou=.6, max_det=300,
                               device='cpu', half=False, rect=False, batch=4,
                               save=False, save_txt=False, verbose=False, stream=False)
        for iid, result in zip(ids, output):
            boxes = result.boxes
            detections = np.column_stack((boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy())).astype(np.float32)
            predictions[iid] = detections
            records.append({'image_id': iid, 'detections': detections.tolist(),
                            'gt_boxes': truth[iid]['boxes'].tolist(), 'gt_labels': truth[iid]['labels'].tolist()})
        print(f'Historical independent reference: {min(start+4,117)}/117', flush=True)
    ap, mean, count = detection_ap50(predictions, truth)
    report = {'status': 'PASS_REFERENCE_ONLY', 'checkpoint': str(args.checkpoint),
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'same_fixed_split': True, 'validation_images': 117, 'detection_map50': mean,
              'class_AP50': ap, 'GT_count': count, 'ultralytics': ultralytics.__version__,
              'inference': {'imgsz': 640, 'rect': False, 'conf': .001, 'iou': .6, 'max_det': 300, 'device': 'cpu'},
              'evaluation': 'Same local native-GT one-to-one matching and 101-point AP as joint models.',
              'limitations': 'Historical separate YOLO11s detector, different architecture/initialization/augmentation/80-epoch budget. Not a controlled architecture ablation, not part of the shared model. Historical COCO pretrained initialization must be disclosed; no new weights or datasets downloaded.'}
    (args.output/'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output/'predictions_and_truth.json').write_text(json.dumps(records), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
