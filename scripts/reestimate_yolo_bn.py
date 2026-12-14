"""A fixed training-only BN statistics sweep; parameters and other buffers immutable."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader
from src.data import UnifiedDataset, collate
from src.yolo_joint import YOLOJointNet


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--baseline-evaluation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    source_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    cp = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = cp['config']; assert cfg['model_type'] == 'yolo_joint' and cfg['imgsz'] == 640
    split_path = Path('artifacts/split_manifest.json')
    assert cfg['split_sha256'] == hashlib.sha256(split_path.read_bytes()).hexdigest()
    split = json.loads(split_path.read_text(encoding='utf-8'))
    assert len(split['train_ids']) == 468 and set(split['train_ids']).isdisjoint(split['val_ids'])
    data = UnifiedDataset('data', ids=split['train_ids'], imgsz=640, augment=False)
    loader = DataLoader(data, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate)
    net = YOLOJointNet(architecture=cfg['yolo_architecture']).train()
    net.load_state_dict(cp['model'], strict=True); net.requires_grad_(False)
    modules = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momentum = [m.momentum for m in modules]
    for m in modules:
        m.reset_running_stats(); m.momentum = None
    count = 0; calls = [0]; started = time.perf_counter()
    def hook(module, inputs, outputs): calls[0] += 1
    handle = net.backbone.register_forward_hook(hook)
    for batch in loader:
        net(batch['images']); count += len(batch['targets'])
        if count % 40 == 0 or count == 468: print('Training-only BN statistics', count, '/468', flush=True)
    handle.remove(); assert count == 468 and calls[0] == 117
    for m, value in zip(modules, momentum): m.momentum = value
    net.eval()
    changed = [k for k, v in net.state_dict().items() if not torch.equal(v, cp['model'][k])]
    assert changed and all(k.endswith(('running_mean', 'running_var', 'num_batches_tracked')) for k in changed)
    assert all(torch.equal(p, cp['model'][name]) for name, p in net.named_parameters())
    candidate = args.output/'bn_reestimated.pt'
    torch.save({'model': net.state_dict(), 'config': cfg, 'epoch': cp.get('best_epoch', cp.get('epoch')),
                'bn_reestimation': {'source_sha256': source_sha, 'train_images': 468, 'batch_size': 4,
                    'changed_parameters': 0, 'changed_BN_buffers': changed}}, candidate)
    report = {'status': 'BN_STATISTICS_REESTIMATED_VALIDATION_PENDING', 'source_sha256': source_sha,
              'candidate_sha256': hashlib.sha256(candidate.read_bytes()).hexdigest(), 'train_images': count,
              'backbone_calls': calls[0], 'batchnorm_layers': len(modules), 'changed_parameters': 0,
              'changed_BN_buffers': changed, 'statistics_seconds': time.perf_counter()-started}
    with (args.output/'evaluation.log').open('x', encoding='utf-8') as log:
        command = [sys.executable, '-u', 'scripts/evaluate_yolo_joint.py', '--checkpoint', str(candidate),
                   '--output', str(args.output/'evaluation'), '--device', 'cpu', '--batch-size', '1']
        log.write(json.dumps(command)+'\n'); log.flush()
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    assert result.returncode == 0
    base = json.loads((args.baseline_evaluation/'metrics.json').read_text(encoding='utf-8'))
    metrics = json.loads((args.output/'evaluation/metrics.json').read_text(encoding='utf-8'))
    assert base['checkpoint_sha256'] == source_sha and metrics['validation_images'] == 117
    keys = ['classification_map', 'detection_map50', 'segmentation_miou']
    difference = {k: metrics[k]-base[k] for k in keys}
    report.update(status='COMPLETE_FIXED_BN_PILOT', baseline={k: base[k] for k in keys},
                  candidate={k: metrics[k] for k in keys}, candidate_minus_baseline=difference,
                  continuation_gate_passed=all(v >= 0 for v in difference.values()) and max(difference[k] for k in keys[1:]) >= .001)
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == source_sha
    (args.output/'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ['status', 'candidate', 'candidate_minus_baseline', 'continuation_gate_passed']}, indent=2))


if __name__ == '__main__':
    main()
