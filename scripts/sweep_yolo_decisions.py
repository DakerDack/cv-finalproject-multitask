"""Registered decision-calibration sweep; one shared forward per batch for all candidates."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data import (UnifiedDataset, collate, read_annotations, native_detection_target,
                      rasterize_multilabel_native, restore_mask)
from src.metrics import classification_ap, detection_ap50, SegmentationConfusion
from src.yolo_joint import YOLOJointNet, decode_yolo
from src.yolo_postprocess import calibrate_outputs


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=['background_and_detection', 'class_prior'], default='background_and_detection')
    p.add_argument('--background-bias', type=float, default=0.)
    p.add_argument('--imgsz', type=int)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = checkpoint['config']; assert cfg['model_type'] == 'yolo_joint'
    split_path = Path('artifacts/split_manifest.json')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    assert hashlib.sha256(split_path.read_bytes()).hexdigest() == cfg['split_sha256']
    dataset = UnifiedDataset('data', ids=split['val_ids'], imgsz=args.imgsz or cfg['imgsz'])
    assert len(dataset) == 117
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    device = torch.device(args.device)
    net = YOLOJointNet(architecture=cfg['yolo_architecture']).to(device).eval()
    net.load_state_dict(checkpoint['model'], strict=True)
    if args.stage == 'background_and_detection':
        variants = [{'name': 'raw', 'alpha': 0., 'gamma': 0., 'delta': 0.}]
        variants += [{'name': f'background_{d:g}', 'alpha': 0., 'gamma': 0., 'delta': d} for d in [.25, .5, 1., math.log(4)]]
        variants += [{'name': f'detection_{a:g}', 'alpha': a, 'gamma': 0., 'delta': 0.} for a in [.25, .5, 1.]]
    else:
        variants = [{'name': f'class_prior_{g:g}', 'alpha': 0., 'gamma': g, 'delta': args.background_bias} for g in [0., .25, .5, 1.]]
    annotations, info = read_annotations('data', 'train')
    regions = defaultdict(list)
    for region in annotations['segmentation']['annotations']:
        regions[region['image_id']].append(region)
    confusions = {v['name']: SegmentationConfusion() for v in variants}
    detections = {v['name']: {} for v in variants}
    gt = {}; truth = []; scores = []; count = 0; calls = [0]
    def count_forward(module, args, output): calls[0] += 1
    hook = net.backbone.register_forward_hook(count_forward)
    started = time.perf_counter()
    for batch in loader:
        result = net(batch['images'].to(device))
        truth.extend(batch['class_targets'].numpy())
        scores.extend(result['classification'].sigmoid().cpu().numpy())
        metas = [t['metadata'] for t in batch['targets']]
        by_alpha = {alpha: decode_yolo(calibrate_outputs(result, det_prior=alpha)['detection'], metas)
                    for alpha in sorted({v['alpha'] for v in variants})}
        native_truth = {}
        for target in batch['targets']:
            iid = target['image_id']
            gt[iid] = native_detection_target(dataset.boxes[iid])
            native_truth[iid] = rasterize_multilabel_native(info[iid], regions[iid])
        for v in variants:
            adjusted = calibrate_outputs(result, seg_prior=v['gamma'], background_bias=v['delta'])
            masks = adjusted['segmentation'].argmax(1).cpu().numpy().astype(np.uint8)
            for i, target in enumerate(batch['targets']):
                iid = target['image_id']
                detections[v['name']][iid] = by_alpha[v['alpha']][i]
                confusions[v['name']].add(restore_mask(masks[i], metas[i]), native_truth[iid])
        count += len(batch['targets'])
        if count % 10 == 0 or count == 117: print(f'Decision sweep {count}/117', flush=True)
    hook.remove(); assert calls[0] == len(loader)
    class_ap, class_mean = classification_ap(truth, scores)
    results = []
    for variant in variants:
        ap, mean, n_gt = detection_ap50(detections[variant['name']], gt)
        seg = confusions[variant['name']].report()
        results.append({**variant, 'classification_map': class_mean, 'detection_map50': mean,
                        'segmentation_miou': seg['miou'], 'class_AP': class_ap,
                        'detection_AP50': ap, 'detection_gt_count': n_gt, 'segmentation': seg})
    report = {'status': 'DEVELOPMENT_INFERENCE_CONFIG_COMPARISON', 'stage': args.stage,
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'checkpoint': str(args.checkpoint), 'epoch': checkpoint.get('best_epoch'),
              'imgsz': dataset.imgsz, 'device': str(device), 'validation_images': count,
              'backbone_calls': calls[0], 'batch_size': args.batch_size,
              'elapsed_seconds': time.perf_counter()-started, 'results': results,
              'detection_prior_order': 'Choose original single best label per anchor, reweight that class score, then confidence threshold/class-aware NMS/max300. Same model image confidence; no GT classes used.',
              'limitations': 'Same already-used development validation set. No test data, no weights changed, no new training gains. Selection bias is not removed by later bootstrap.'}
    (args.output/'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps([{k: r[k] for k in ['name', 'classification_map', 'detection_map50', 'segmentation_miou']} for r in results], indent=2))


if __name__ == '__main__': main()
