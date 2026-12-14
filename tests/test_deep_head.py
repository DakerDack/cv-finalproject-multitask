"""Real training-image gradient and strict checkpoint tests for deeper towers."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.data import UnifiedDataset, collate
from src.losses import JointLoss
from src.research_model import build_model, load_initial_weights


def main():
    torch.set_num_threads(4)
    checkpoint = torch.load('outputs/joint_fcos_512_balanced_flip_v1/best_joint.pt', map_location='cpu', weights_only=False)
    torch.manual_seed(42)
    base = build_model({'fcos_num_convs': 2})
    base_stream = torch.get_rng_state().clone()
    torch.manual_seed(42)
    net = build_model({'fcos_num_convs': 4})
    assert torch.equal(base_stream, torch.get_rng_state()), 'New tower init must not shift paired sampler/dropout stream'
    missing = load_initial_weights(net, checkpoint['model'])
    assert len(missing) == 16
    for name, value in checkpoint['model'].items():
        assert torch.equal(net.state_dict()[name], value), name
    split = json.loads(Path('artifacts/split_manifest.json').read_text(encoding='utf-8'))
    dataset = UnifiedDataset('data', ids=split['train_ids'], imgsz=128)
    batch = collate([dataset[0], dataset[1]])
    net.train()
    predictions = net(batch['images'])
    loss, parts = JointLoss(3, 1, 2)(predictions, batch)
    norms = {}
    for name in ['classification', 'detection', 'segmentation']:
        grad = torch.autograd.grad(parts[name], net.backbone.layer2[0].conv1.weight, retain_graph=True)[0]
        norms[name] = float(grad.norm()); assert torch.isfinite(grad).all() and norms[name] > 0
    before = net.backbone.layer2[0].conv1.weight.detach().clone()
    opt = torch.optim.SGD(net.parameters(), lr=1e-4)
    opt.zero_grad(); loss.backward(); opt.step()
    assert not torch.equal(before, net.backbone.layer2[0].conv1.weight)
    deployed = build_model({'fcos_num_convs': 4})
    deployed.load_state_dict(net.state_dict(), strict=True)
    report = {'status': 'PASS_ENGINEERING_ONLY', 'training_images': [dataset.ids[0], dataset.ids[1]],
              'new_tensors': missing, 'base_parameters': sum(p.numel() for p in base.parameters()),
              'deep_parameters': sum(p.numel() for p in net.parameters()), 'shared_layer2_gradient_norms': norms,
              'note': 'Two real training-image CPU gradient checks; not validation performance.'}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
