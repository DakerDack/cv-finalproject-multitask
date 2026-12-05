"""End-to-end CPU temperature test using synthetic weights, never delivery models."""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.inference import JointPredictor
from src.model import UnifiedMultiTaskNet

ROOT = Path(__file__).resolve().parents[1]


def copy_outputs(output):
    return {'classification': output['classification'].clone(),
            'segmentation': output['segmentation'].clone(),
            'detection': [{key: value.clone() if torch.is_tensor(value) else value
                           for key, value in head.items()} for head in output['detection']]}


def main():
    torch.set_num_threads(2)
    torch.manual_seed(1347)
    directory = ROOT/'artifacts/tests'/('calibration_'+uuid.uuid4().hex)
    directory.mkdir(parents=True, exist_ok=False)
    paths = [directory/name for name in ('temperature_1.pt', 'temperature_2.pt', 'invalid.pt')]
    lines = ['Synthetic FCOS checkpoint metadata test only; no training/validation/test images or performance claims.']
    try:
        net = UnifiedMultiTaskNet(pretrained=False, fpn_channels=32, detector='fcos')
        with torch.no_grad():
            # Fixed nonzero logits make expected smoothing exact and nontrivial.
            net.class_head[-1].weight.zero_()
            net.class_head[-1].bias.copy_(torch.linspace(-4, 4, 10))
            net.fcos_head.classification_head.cls_logits.weight.zero_()
            net.fcos_head.classification_head.cls_logits.bias.fill_(2.)
            net.fcos_head.regression_head.bbox_reg.weight.zero_()
            net.fcos_head.regression_head.bbox_reg.bias.fill_(1.)
            net.fcos_head.regression_head.bbox_ctrness.weight.zero_()
            net.fcos_head.regression_head.bbox_ctrness.bias.fill_(2.)
        state = net.state_dict()
        config = {'imgsz': 64, 'fpn_channels': 32, 'detector': 'fcos'}
        for temperature, path in zip((1., 2.), paths):
            torch.save({'model': state, 'config': {**config, 'classification_temperature': temperature}}, path)
        image = (np.arange(37*61*3, dtype=np.uint32).reshape(37, 61, 3) % 256).astype(np.uint8)
        results, raw_outputs, call_counts, predictors = [], [], [], []
        for path in paths[:2]:
            predictor = JointPredictor(path, 'cpu')
            predictors.append(predictor)
            calls, raw = [], []
            backbone_hook = predictor.model.backbone.register_forward_hook(lambda *args: calls.append(1))
            output_hook = predictor.model.register_forward_hook(lambda module, inputs, output: raw.append(copy_outputs(output)))
            results.append(predictor.predict(image, det_threshold=.5))
            backbone_hook.remove()
            output_hook.remove()
            assert len(calls) == len(raw) == 1
            call_counts.append(len(calls))
            raw_outputs.append(raw[0])
        first, second = results
        logits = raw_outputs[0]['classification'][0]
        np.testing.assert_allclose(first['scores'], logits.sigmoid().numpy(), rtol=1e-6)
        np.testing.assert_allclose(second['scores'], (logits/2).sigmoid().numpy(), rtol=1e-6)
        assert np.all(np.abs(second['scores']-.5) < np.abs(first['scores']-.5))
        assert np.array_equal(first['scores'] >= .5, second['scores'] >= .5)
        lines.append('PASS: T1/T2 use identical state_dict; T2 equals sigmoid(logit/2), smoothly moves every nonzero logit probability toward .5.')
        for name in ('classification', 'segmentation'):
            assert torch.equal(raw_outputs[0][name], raw_outputs[1][name])
        for head1, head2 in zip(raw_outputs[0]['detection'], raw_outputs[1]['detection']):
            for name in head1:
                if torch.is_tensor(head1[name]):
                    assert torch.equal(head1[name], head2[name])
                else:
                    assert head1[name] == head2[name]
        assert len(first['detections']) > 0, 'Detection invariance must test actual nonempty predictions'
        for key in ('detections', 'mask', 'detection_image', 'segmentation_image'):
            assert np.array_equal(first[key], second[key]), key
        assert all(torch.equal(predictors[0].model.state_dict()[name], predictors[1].model.state_dict()[name])
                   for name in state)
        lines.append(f'PASS: raw detection/segmentation tensors and all native outputs are exactly identical; nonempty detections={len(first["detections"])}; shared backbone calls T1/T2={call_counts}.')
        for temperature in (0., -1.):
            # Invalid temperature is rejected before any model construction/loading.
            torch.save({'model': {}, 'config': {**config, 'classification_temperature': temperature}}, paths[2])
            try:
                JointPredictor(paths[2], 'cpu')
            except ValueError as error:
                assert 'temperature' in str(error).lower()
            else:
                raise AssertionError(f'Invalid temperature accepted: {temperature}')
        lines.append('PASS: T=0 and T=-1 rejected with explicit temperature validation errors.')
    finally:
        for path in paths:
            path.unlink(missing_ok=True)
        directory.rmdir()
    print('\n'.join(lines))
    log = ROOT/'artifacts/calibration_test.log'
    with log.open('a', encoding='utf-8') as stream:
        stream.write('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
