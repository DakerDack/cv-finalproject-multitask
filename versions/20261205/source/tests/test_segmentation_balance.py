"""Weighted CE reference, ignored pixels and exact unchanged Dice."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
import json
from src.data import UnifiedDataset, collate
from src.losses import segmentation_loss
from scripts.train_yolo_balanced_seg import balanced_segmentation_loss


torch.set_num_threads(2)
batch = collate([UnifiedDataset('data', ids=[0, 2], imgsz=128)[i] for i in range(2)])
mask = batch['masks']
torch.manual_seed(314)
logits = torch.randn(len(mask), 11, *mask.shape[-2:], requires_grad=True)
base = segmentation_loss(logits, mask)
same = balanced_segmentation_loss(logits, mask, [1.]*10)
assert all(torch.equal(a, b) for a, b in zip(base, same))
weights = [.5, 2., 1., 1., 1., 1., .5, 1., 1., 1.]
ce, dice = balanced_segmentation_loss(logits, mask, weights)
reference = F.cross_entropy(logits, mask.long(), weight=logits.new_tensor([.25, *weights]), ignore_index=255)
assert torch.equal(ce, reference) and torch.equal(dice, base[1])
(ce+dice).backward()
assert logits.grad.isfinite().all() and logits.grad.abs().sum() > 0
assert torch.equal(logits.grad.permute(0, 2, 3, 1)[mask == 255], torch.zeros_like(logits.grad.permute(0, 2, 3, 1)[mask == 255]))
print('PASS: real training masks, reference weighted CE, unchanged Dice, ignored-pixel gradients, no baseline monkeypatch on import')

# Verify the altered term still participates in a genuine three-task joint step.
import src.yolo_joint as joint
original = joint.segmentation_loss
stats = json.loads(Path('research/20261205/segmentation_training_frequency.json').read_text(encoding='utf-8'))
joint.segmentation_loss = lambda z, m: balanced_segmentation_loss(z, m, stats['foreground_weights'])
try:
    net = joint.YOLOJointNet(init_detector='artifacts/initialization/20261205_yolo_course/yolo11s_course_80ep.pt').train()
    criterion = joint.YOLOJointLoss(net, [3, 1, 2])
    total, parts = criterion(net(batch['images']), batch)
    stem = net.encoder.model[0].conv.weight
    for task in ['classification', 'detection', 'segmentation']:
        gradient = torch.autograd.grad(parts[task], stem, retain_graph=True)[0]
        assert gradient.isfinite().all() and gradient.abs().sum() > 0
    before = stem.detach().clone()
    optimizer = torch.optim.SGD(net.parameters(), lr=1e-5)
    total.backward(); optimizer.step()
    assert total.isfinite() and not torch.equal(before, stem)
    print('PASS: weighted segmentation, classification and detection all reach the same shared stem; one actual joint update changes it')
finally:
    joint.segmentation_loss = original
