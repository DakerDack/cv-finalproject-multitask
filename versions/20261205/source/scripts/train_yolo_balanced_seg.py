"""One train-frequency-weighted segmentation CE over the frozen joint trainer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch.nn.functional as F
from src.losses import segmentation_loss as original_segmentation_loss


def balanced_segmentation_loss(logits, mask, foreground_weights):
    # Reuse the exact existing Dice term, including present-class/ignore handling.
    _, dice = original_segmentation_loss(logits, mask)
    weight = logits.new_tensor([.25, *foreground_weights])
    ce = F.cross_entropy(logits, mask.long(), weight=weight, ignore_index=255)
    return ce, dice


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    stats_path = Path(cfg['segmentation_balance']['training_counts_file'])
    assert hashlib.sha256(stats_path.read_bytes()).hexdigest() == cfg['segmentation_balance']['training_counts_sha256']
    stats = json.loads(stats_path.read_text(encoding='utf-8'))
    assert stats['test_data_used'] is False and stats['validation_data_used'] is False
    weights = stats['foreground_weights']
    assert len(weights) == 10 and min(weights) > 0
    import src.yolo_joint as joint
    from scripts import train_yolo_joint as baseline
    joint.segmentation_loss = lambda logits, mask: balanced_segmentation_loss(logits, mask, weights)
    baseline.main()
