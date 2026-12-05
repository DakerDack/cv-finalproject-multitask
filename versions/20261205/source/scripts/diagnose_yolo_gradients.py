"""Training-image, eval-mode task gradient directions; no optimizer or tuning."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.data import UnifiedDataset, collate
from src.yolo_joint import YOLOJointNet, YOLOJointLoss
from scripts.diagnose_gradients import select_training_images


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    assert not args.output.exists()
    torch.set_num_threads(4)
    source_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = checkpoint['config']; assert cfg['model_type'] == 'yolo_joint'
    split_path = Path('artifacts/split_manifest.json')
    assert hashlib.sha256(split_path.read_bytes()).hexdigest() == cfg['split_sha256']
    split = json.loads(split_path.read_text(encoding='utf-8'))
    base = UnifiedDataset('data', ids=split['train_ids'], imgsz=cfg['imgsz'])
    ids = select_training_images(base)
    assert set(ids).isdisjoint(split['val_ids'])
    device = torch.device(args.device)
    net = YOLOJointNet(architecture=cfg['yolo_architecture']).to(device).eval()
    net.load_state_dict(checkpoint['model'], strict=True)
    criterion = YOLOJointLoss(net, cfg['weights'])
    parameters = [net.encoder.model[0].conv.weight, net.encoder.model[4].cv1.conv.weight]
    layers = ['shared_stem', 'shared_c3_block']
    rows = []; started = time.perf_counter()
    for iid in ids:
        batch = collate([base[base.ids.index(iid)]])
        result = net(batch['images'].to(device))
        total, parts = criterion(result, batch)
        gradients = {}
        for task in ['classification', 'detection', 'segmentation']:
            values = torch.autograd.grad(parts[task], parameters, retain_graph=task != 'segmentation')
            assert all(torch.isfinite(v).all() for v in values)
            gradients[task] = [v.detach().float().flatten() for v in values]
        row = {'image_id': iid, 'unweighted_loss': {t: float(parts[t].detach()) for t in gradients}, 'layers': {}}
        for index, name in enumerate(layers):
            norms = {task: float(values[index].norm()) for task, values in gradients.items()}
            directions = {}
            for a, b in [('classification', 'detection'), ('classification', 'segmentation'), ('detection', 'segmentation')]:
                denominator = norms[a]*norms[b]
                directions[a+'__'+b] = float(torch.dot(gradients[a][index], gradients[b][index])/denominator) if denominator else None
            row['layers'][name] = {'unweighted_L2': norms, 'cosine': directions}
        rows.append(row)
        print(json.dumps(row), flush=True)
    changed = [k for k, v in net.state_dict().items() if not torch.equal(v.detach().cpu(), checkpoint['model'][k])]
    assert not changed and hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == source_hash
    report = {'status': 'TRAINING_ONLY_GRADIENT_DIAGNOSTIC', 'checkpoint_sha256': source_hash,
              'training_image_ids': ids, 'imgsz': cfg['imgsz'], 'device': str(device),
              'model_state_tensors_changed': changed, 'optimizer_steps': 0, 'per_image': rows,
              'elapsed_seconds': time.perf_counter()-started,
              'summary': {layer: {pair: {'mean_cosine': float(np.mean([r['layers'][layer]['cosine'][pair] for r in rows if r['layers'][layer]['cosine'][pair] is not None])),
                                       'negative_images': sum(r['layers'][layer]['cosine'][pair] is not None and r['layers'][layer]['cosine'][pair] < 0 for r in rows)}
                                  for pair in rows[0]['layers'][layer]['cosine']} for layer in layers},
              'limitations': 'At most ten deterministic training images in eval mode, no augmentation/optimizer. Layer- and content-specific gradients do not prove negative transfer or an optimal loss weighting; no validation/test performance claim.'}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
