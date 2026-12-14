"""One controlled course-only HSV augmentation over the frozen joint trainer."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from src.data import UnifiedDataset, MEAN, STD
from scripts import train_yolo_joint as baseline


class PhotometricDataset(UnifiedDataset):
    photo_seed = 42

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Separate stream preserves the baseline's H/V/90-degree draws and shuffle.
        self.photo_rng = np.random.default_rng(self.photo_seed+1701)

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if self.augment:
            image = sample['image'].numpy().transpose(1, 2, 0)
            rgb = np.clip(np.rint((image*STD+MEAN)*255), 0, 255).astype(np.uint8)
            hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
            gains = self.photo_rng.uniform(-1, 1, 3)*[.015*180, .3, .2]
            lut = np.arange(256, dtype=np.float32)
            h = ((lut+gains[0]) % 180).astype(np.uint8)
            s = np.clip(lut*(1+gains[1]), 0, 255).astype(np.uint8); s[0] = 0
            v = np.clip(lut*(1+gains[2]), 0, 255).astype(np.uint8)
            hsv = cv2.merge((cv2.LUT(hue, h), cv2.LUT(saturation, s), cv2.LUT(value, v)))
            rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)/255
            sample['image'] = torch.from_numpy(((rgb-MEAN)/STD).transpose(2, 0, 1).copy())
        return sample


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    PhotometricDataset.photo_seed = cfg['seed']
    baseline.UnifiedDataset = PhotometricDataset
    original_train_epoch = baseline.train_epoch
    photo_epoch = [0]

    def logged_train_epoch(net, loader, criterion, opt, scaler, device, ema):
        stats = original_train_epoch(net, loader, criterion, opt, scaler, device, ema)
        photo_epoch[0] += 1
        # Baseline last_joint saves global RNGs; preserve this private stream too.
        state = {'epoch': photo_epoch[0], 'private_hsv_rng': loader.dataset.base.photo_rng.bit_generator.state}
        path = Path('outputs')/cfg['run_name']/f'photo_rng_after_epoch_{photo_epoch[0]:03d}.json'
        path.write_text(json.dumps(state, indent=2), encoding='utf-8')
        return stats

    baseline.train_epoch = logged_train_epoch
    baseline.main()
