"""Controlled joint fine-tuning with right-angle rotations and optional EMA.

Uses the existing data, architecture, losses and native validation. No downloads.
The final EMA candidate is one ordinary shared-backbone checkpoint, not inference
ensembling. This entry point keeps the original loss-ablation trainer unchanged.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset
from src.data import UnifiedDataset, collate
from src.losses import JointLoss
from src.model import UnifiedMultiTaskNet
from scripts.train import json_safe, validate


def rotate_sample(sample, k, size):
    """CCW rotation of square letterbox, mask and continuous xyxy box edges."""
    sample = dict(sample)
    sample['image'] = torch.rot90(sample['image'], k, (-2, -1))
    sample['mask'] = torch.rot90(sample['mask'], k, (-2, -1))
    boxes = sample['boxes'].clone()
    for _ in range(k):
        x0, y0, x1, y1 = boxes.unbind(1)
        boxes = torch.stack((y0, size-x1, y1, size-x0), dim=1)
    sample['boxes'] = boxes
    # Training losses use boxes/masks in the rotated canvas, not inverse metadata.
    return sample


class RotationDataset(Dataset):
    def __init__(self, base):
        self.base = base
    def __len__(self):
        return len(self.base)
    def __getitem__(self, index):
        return rotate_sample(self.base[index], int(np.random.randint(4)), self.base.imgsz)


def train_epoch(net, loader, criterion, opt, scaler, device, ema):
    net.train(); sums = {}; count = 0; clipped = 0; steps = 0; skipped = 0
    for batch in loader:
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=True):
            loss, parts = criterion(net(batch['images'].to(device)), batch)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite joint loss')
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        old_scale = scaler.get_scale()
        scaler.step(opt); scaler.update()
        step_skipped = scaler.get_scale() < old_scale
        if ema is not None and not step_skipped:
            ema.update_parameters(net)
        skipped += int(step_skipped); clipped += int(norm > 5); steps += 1
        n = len(batch['targets']); count += n
        for k, value in {'loss': loss, **parts, 'gradient_norm': norm}.items():
            sums[k] = sums.get(k, 0.)+float(value.detach())*n
    return {**{k: v/count for k, v in sums.items()}, 'clipped_step_fraction': clipped/steps,
            'skipped_amp_steps': skipped}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    out = Path('outputs')/cfg['run_name']
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    device = torch.device('cuda:0')
    split_file = Path('artifacts/split_manifest.json')
    split = json.loads(split_file.read_text(encoding='utf-8'))
    assert len(split['train_ids']) == 468 and len(split['val_ids']) == 117
    assert set(split['train_ids']).isdisjoint(split['val_ids'])
    initial = Path(cfg['init_from'])
    checkpoint = torch.load(initial, map_location='cpu', weights_only=False)
    split_sha = hashlib.sha256(split_file.read_bytes()).hexdigest()
    assert checkpoint['config']['split_sha256'] == split_sha
    net = UnifiedMultiTaskNet(pretrained=False, fpn_channels=96, detector='fcos').to(device)
    net.load_state_dict(checkpoint['model'], strict=True)
    assert min(cfg['weights']) > 0
    criterion = JointLoss(*cfg['weights'])
    base = UnifiedDataset('data', 'train', split['train_ids'], imgsz=cfg['imgsz'], augment=True)
    dataset = RotationDataset(base) if cfg['rotation90'] else base
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=0,
                        pin_memory=True, collate_fn=collate)
    val_loader = DataLoader(UnifiedDataset('data', 'train', split['val_ids'], imgsz=cfg['imgsz']),
                            batch_size=cfg['batch_size'], shuffle=False, num_workers=0, collate_fn=collate)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg['epochs'], eta_min=cfg['lr']*.03)
    scaler = torch.amp.GradScaler('cuda')
    ema = None
    if cfg['ema_decay']:
        ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(cfg['ema_decay']), use_buffers=True)
        ema.update_parameters(net)
    config = {**cfg, 'detector': 'fcos', 'fpn_channels': 96, 'split_sha256': split_sha,
              'cls_weight': cfg['weights'][0], 'det_weight': cfg['weights'][1], 'seg_weight': cfg['weights'][2],
              'initial_checkpoint_sha256': hashlib.sha256(initial.read_bytes()).hexdigest(),
              'pretrained_source': 'Inherited ImageNet1K_V1 history via supplied joint checkpoint; no download',
              'runtime': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': sys.version,
                          'gpu': torch.cuda.get_device_name(), 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()},
              'command': [sys.executable, *sys.argv], 'generated_utc': datetime.now(timezone.utc).isoformat()}
    (out/'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    with zipfile.ZipFile(out/'source.zip', 'x') as z:
        for folder in ['src', 'scripts', 'tests']:
            for path in Path(folder).glob('*.py'):
                z.write(path, path)
        z.write(args.config, 'research_job.json'); z.write(split_file, split_file)
    (out/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')
    print(json.dumps(config, ensure_ascii=False), flush=True)
    best = -float('inf'); rows = []
    for epoch in range(1, cfg['epochs']+1):
        tic = time.perf_counter()
        stats = train_epoch(net, loader, criterion, opt, scaler, device, ema)
        candidate = net if ema is None else ema.module
        metrics = validate(candidate, val_loader, Path('data'), device, criterion=criterion)
        score = float(np.mean([metrics[k] for k in ['classification_map', 'detection_map50', 'segmentation_miou']]))
        row = {'epoch': epoch, 'lr': opt.param_groups[0]['lr'],
               **{'train_'+k: float(v) for k, v in stats.items()},
               **{'val_'+k: float(v) for k, v in metrics['validation_losses'].items()},
               'val_cls_mAP': metrics['classification_map'], 'val_det_mAP50': metrics['detection_map50'],
               'val_seg_mIoU': metrics['segmentation_miou'], 'val_mean_score': score,
               'elapsed_seconds': time.perf_counter()-tic,
               'peak_gpu_mb': torch.cuda.max_memory_allocated()/2**20}
        rows.append(row)
        with (out/'history.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader(); writer.writerows(rows)
        if score > best:
            best = score
            torch.save({'model': candidate.state_dict(), 'config': config, 'best_epoch': epoch,
                        'validation': metrics}, out/'best_joint.pt')
            (out/'best_metrics.json').write_text(json.dumps(json_safe(metrics), ensure_ascii=False, indent=2), encoding='utf-8')
        scheduler.step()
        torch.save({'model': candidate.state_dict(), 'config': config, 'best_epoch': epoch,
                    'validation': metrics}, out/'last_evaluation.pt')
        torch.save({'model': net.state_dict(), 'ema': None if ema is None else ema.state_dict(),
                    'config': config, 'epoch': epoch, 'validation': metrics, 'optimizer': opt.state_dict(),
                    'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                    'rng_state': {'python': random.getstate(), 'numpy': np.random.get_state(),
                                  'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}}, out/'last_joint.pt')
        print(f"Epoch {epoch}/{cfg['epochs']} cls={row['val_cls_mAP']:.6f} det={row['val_det_mAP50']:.6f} seg={row['val_seg_mIoU']:.6f} best_mean={best:.6f}", flush=True)
    print('Finished', out, flush=True)


if __name__ == '__main__':
    main()
