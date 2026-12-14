"""Geometry and EMA checks needed before new full training."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from scripts.train_research import rotate_sample


def main():
    image = torch.arange(3*8*8).reshape(3, 8, 8)
    mask = torch.zeros(8, 8, dtype=torch.long); mask[1:4, 2:6] = 1
    sample = {'image': image, 'mask': mask, 'boxes': torch.tensor([[2., 1., 6., 4.]]), 'cls': torch.ones(10)}
    for k in range(4):
        rotated = rotate_sample(sample, k, 8)
        yy, xx = torch.where(rotated['mask'] == 1)
        expected = torch.tensor([[xx.min(), yy.min(), xx.max()+1, yy.max()+1]])
        assert torch.equal(rotated['boxes'], expected)
        assert torch.equal(rotated['image'], torch.rot90(image, k, (-2, -1)))
        assert torch.equal(rotated['cls'], sample['cls'])
        back = rotate_sample(rotated, (4-k) % 4, 8)
        assert torch.equal(back['boxes'], sample['boxes']) and torch.equal(back['mask'], mask)
    assert torch.equal(sample['image'], image) and torch.equal(sample['boxes'], torch.tensor([[2., 1., 6., 4.]]))
    empty = {**sample, 'boxes': torch.zeros(0, 4)}
    assert rotate_sample(empty, 3, 8)['boxes'].shape == (0, 4)
    net = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    avg = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(.5), use_buffers=True)
    avg.update_parameters(net)
    first = {k: v.clone() for k, v in net.state_dict().items()}
    with torch.no_grad():
        for p in net.parameters(): p.add_(2.)
        net[1].running_mean.add_(2.)
    avg.update_parameters(net)
    for k, v in avg.module.state_dict().items():
        if torch.is_floating_point(v):
            assert torch.allclose(v, .5*first[k]+.5*net.state_dict()[k]), k
    deployed = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    deployed.load_state_dict(avg.module.state_dict(), strict=True)
    print('PASS synchronized four rotations, empty boxes, no input mutation, EMA float/buffer arithmetic and single-model strict load')


if __name__ == '__main__':
    main()
