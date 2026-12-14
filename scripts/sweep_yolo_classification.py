"""Registered single-model classification logit fusion; one shared forward."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data import UnifiedDataset, collate
from src.metrics import classification_ap
from src.yolo_joint import YOLOJointNet
from src.yolo_postprocess import calibrate_outputs


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = checkpoint['config']; assert cfg['model_type'] == 'yolo_joint'
    split_path = Path('artifacts/split_manifest.json')
    assert hashlib.sha256(split_path.read_bytes()).hexdigest() == cfg['split_sha256']
    split = json.loads(split_path.read_text(encoding='utf-8'))
    data = UnifiedDataset('data', ids=split['val_ids'], imgsz=cfg['imgsz'])
    loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate)
    net = YOLOJointNet(architecture=cfg['yolo_architecture']).eval()
    net.load_state_dict(checkpoint['model'], strict=True)
    betas = [0., .25, .5, .75, 1.]
    logits = {beta: [] for beta in betas}; scores = {beta: [] for beta in betas}
    labels = []; records = []; calls = [0]; started = time.perf_counter()
    def count(module, inputs, output): calls[0] += 1
    hook = net.backbone.register_forward_hook(count)
    for batch in loader:
        raw = net(batch['images'])
        labels.extend(batch['class_targets'].numpy())
        for beta in betas:
            result = calibrate_outputs(raw, class_mix=beta)
            assert result['detection'] is raw['detection'] and result['segmentation'] is raw['segmentation']
            logits[beta].extend(result['classification'].numpy())
            scores[beta].extend(result['classification'].sigmoid().numpy())
        records.append({'image_id': batch['targets'][0]['image_id'], 'class_targets': batch['class_targets'][0].tolist(),
                        'independent_classification_logits': raw['classification'][0].tolist(),
                        'detector_max_classification_logits': raw['detection'][1]['scores'][0].amax(1).tolist()})
        if len(records) % 10 == 0 or len(records) == 117: print('Classification fusion', len(records), '/117', flush=True)
    hook.remove(); assert len(records) == calls[0] == 117
    rows = []
    truth = np.asarray(labels)
    for beta in betas:
        values = np.asarray(scores[beta]); z = np.asarray(logits[beta], np.float64)
        ap, mean = classification_ap(truth, values)
        rows.append({'beta': beta, 'eligible_final': beta < 1, 'classification_map': mean, 'class_AP': ap,
                     'binary_NLL': float((np.logaddexp(0, z)-truth*z).mean()),
                     'threshold_0.5_FP': int(((values >= .5) & (truth == 0)).sum()),
                     'threshold_0.5_FN': int(((values < .5) & (truth == 1)).sum())})
    report = {'status': 'DEVELOPMENT_SAME_MODEL_CLASSIFICATION_FUSION',
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'epoch': checkpoint.get('best_epoch'), 'validation_images': 117, 'imgsz': cfg['imgsz'],
              'backbone_calls': calls[0], 'detection_and_segmentation_raw_objects_unchanged': True,
              'elapsed_seconds': time.perf_counter()-started, 'results': rows,
              'limitations': 'Already-used development set; beta1 diagnostic only and ineligible. Same raw independent MIL probabilities continue to supply segmentation prior. Inference change, no new training/data/models or hidden-test performance.'}
    (args.output/'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (args.output/'validation_logits.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
