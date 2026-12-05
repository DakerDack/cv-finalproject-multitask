"""Actual course samples: paired geometry/RNG unchanged, image-only augmentation."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.data import UnifiedDataset
from scripts.train_research import RotationDataset
from scripts.train_yolo_photometric import PhotometricDataset

ids = json.loads(Path('artifacts/split_manifest.json').read_text(encoding='utf-8'))['train_ids'][:2]
baseline = RotationDataset(UnifiedDataset('data', ids=ids, imgsz=128, augment=True))
photo = RotationDataset(PhotometricDataset('data', ids=ids, imgsz=128, augment=True))
np.random.seed(87)
a = [baseline[i] for i in range(2)]; rng_a = np.random.get_state()
np.random.seed(87)
b = [photo[i] for i in range(2)]; rng_b = np.random.get_state()
assert rng_a[0] == rng_b[0] and np.array_equal(rng_a[1], rng_b[1]) and rng_a[2:] == rng_b[2:]
for left, right in zip(a, b):
    assert all(torch.equal(left[key], right[key]) for key in ['boxes', 'mask', 'cls'])
    assert not torch.equal(left['image'], right['image']) and torch.isfinite(right['image']).all()
plain = UnifiedDataset('data', ids=ids, imgsz=128)
val = PhotometricDataset('data', ids=ids, imgsz=128)
assert torch.equal(plain[0]['image'], val[0]['image']), 'No validation color transformation'
np.random.seed(87)
repeat = RotationDataset(PhotometricDataset('data', ids=ids, imgsz=128, augment=True))
assert torch.equal(repeat[0]['image'], b[0]['image'])
print('PASS actual train images: paired H/V/rot90 boxes/masks/labels and global RNG unchanged; private HSV deterministic; validation identity. Engineering only.')
