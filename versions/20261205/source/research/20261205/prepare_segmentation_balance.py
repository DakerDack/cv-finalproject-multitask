"""Freeze weights from training masks only; prepare the finite registered jobs."""
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from src.data import UnifiedDataset

torch.set_num_threads(2)
base = Path('research/20261205')
split = json.loads(Path('artifacts/split_manifest.json').read_text(encoding='utf-8'))
ids = sorted(split['train_ids'])
assert len(ids) == 468 and not set(ids) & set(split['val_ids'])
dataset = UnifiedDataset('data', ids=ids, imgsz=640, augment=False)
counts = np.zeros(11, dtype=np.int64)
ignored = 0
for sample in dataset:
    mask = sample['mask'].numpy()
    legal = mask != 255
    counts += np.bincount(mask[legal].reshape(-1), minlength=11)
    ignored += int((~legal).sum())
assert (counts[1:] > 0).all()
weights = np.clip(np.sqrt(counts[1:].mean()/counts[1:]), .5, 2.)
weights /= weights.mean()
stats = {'training_ids': ids, 'training_images': len(ids), 'input_size': 640,
         'class_pixel_counts_including_background': counts.tolist(), 'ignored_padding_pixels': ignored,
         'foreground_weights': weights.tolist(), 'background_weight': .25,
         'split_sha256': hashlib.sha256(Path('artifacts/split_manifest.json').read_bytes()).hexdigest(),
         'validation_data_used': False, 'test_data_used': False,
         'formula': 'clip(sqrt(mean_foreground_count / count_i), .5, 2), then normalize foreground mean to 1',
         'protocol': str(base/'SEGMENTATION_BALANCE_PROTOCOL.md')}
path = base/'segmentation_training_frequency.json'
with path.open('x', encoding='utf-8') as f:
    json.dump(stats, f, indent=2)
control = json.loads((base/'photometric_plan.json').read_text())['jobs'][0]
jobs = []
for seed in [42, 43, 44]:
    job = {k: v for k, v in control.items() if k != 'photometric'}
    job.update(seed=seed, run_name=f'research_20261205_yolojoint_balanced312_s{seed}',
               segmentation_balance={'training_counts_file': str(path),
                                     'training_counts_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    jobs.append(job)
for suffix, rows in [('exploration', jobs[:1]), ('confirmation', jobs[1:])]:
    with (base/('segmentation_balance_'+suffix+'_plan.json')).open('x', encoding='utf-8') as f:
        json.dump({'trainer': 'scripts/train_yolo_balanced_seg.py',
                   'evidence_directory': str(base/('segmentation_balance_'+suffix)), 'jobs': rows}, f, indent=2)
print(json.dumps({'status': 'FROZEN_FROM_468_TRAINING_MASKS_ONLY', 'counts': counts.tolist(), 'foreground_weights': weights.tolist()}))
