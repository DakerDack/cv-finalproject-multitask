"""No new backbone call or weights, and explicit formula tests on real images."""
from pathlib import Path
import argparse
import hashlib
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.data import UnifiedDataset, collate
from src.yolo_joint import YOLOJointNet
from src.yolo_postprocess import YOLOInferenceNet, calibrate_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
                        default=Path(__file__).resolve().parents[2]/'weights/best_joint.pt')
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'找不到最终共享权重：{args.checkpoint}；请提供总包weights目录或 --checkpoint。')
    original_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    torch.set_num_threads(4)
    cp = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    # Build a raw-readout control in memory using the delivered trained tensors.
    cfg = {**cp['config'], **{key: 0. for key in ['detection_image_prior_alpha',
           'segmentation_image_prior_gamma', 'segmentation_background_bias',
           'classification_detection_logit_mix_beta']}}
    raw = YOLOJointNet(architecture=cfg['yolo_architecture']).eval()
    raw.load_state_dict(cp['model'], strict=True)
    adapted = YOLOInferenceNet(cfg).eval(); adapted.load_state_dict(cp['model'], strict=True)
    sample = collate([UnifiedDataset('data', ids=[0], imgsz=128)[0]])['images']
    calls = [0]
    def count(module, args, output): calls[0] += 1
    adapted.backbone.register_forward_hook(count)
    with torch.inference_mode():
        a, b = raw(sample), adapted(sample)
        assert torch.equal(a['classification'], b['classification'])
        assert torch.equal(a['segmentation'], b['segmentation'])
        assert torch.equal(a['detection'][0], b['detection'][0])
        adapted.det_prior = .5; adapted.seg_prior = .25; adapted.background_bias = .5
        c = adapted(sample)
    assert calls == [2], 'Exactly one backbone forward per inference'
    assert torch.equal(a['classification'], c['classification'])
    p = a['classification'].sigmoid().clamp_min(1e-6)
    assert torch.allclose(c['segmentation'][:, 0], a['segmentation'][:, 0]+.5)
    assert torch.allclose(c['segmentation'][:, 1:], a['segmentation'][:, 1:]+.25*p.log()[:, :, None, None])
    v, label = a['detection'][0][:, 4:].max(1)
    cv, clabel = c['detection'][0][:, 4:].max(1)
    assert torch.allclose(cv, v*p.gather(1, label).sqrt())
    assert torch.equal(clabel[v > .001], label[v > .001])
    assert all(torch.equal(value, adapted.state_dict()[key]) for key, value in cp['model'].items())
    for beta in [.25, .5, .75, 1.]:
        # Deliberately different head evidence makes this a meaningful formula test.
        independent = {**a, 'classification': a['classification']+2.}
        mixed = calibrate_outputs(independent, class_mix=beta)
        expected = (1-beta)*independent['classification']+beta*a['detection'][1]['scores'].amax(2)
        assert torch.allclose(mixed['classification'], expected)
        assert mixed['detection'] is independent['detection'] and mixed['segmentation'] is independent['segmentation']
        together = calibrate_outputs(independent, seg_prior=.5, class_mix=beta)
        original_prior = independent['classification'].sigmoid().clamp_min(1e-6).log()
        assert torch.allclose(together['segmentation'][:, 1:], independent['segmentation'][:, 1:]+.5*original_prior[:, :, None, None])
    adapted.det_prior = adapted.seg_prior = adapted.background_bias = 0.
    adapted.class_mix = .5
    with torch.inference_mode():
        fused = adapted(sample)
    assert calls == [3] and torch.allclose(fused['classification'], .5*a['classification']+.5*a['detection'][1]['scores'].amax(2))
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == original_hash
    print('PASS zero-config identity, independent image prior formulas, fixed raw labels, one shared forward, all state tensors unchanged; engineering only')


if __name__ == '__main__': main()
