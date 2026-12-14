"""Actual training-image checks before training the alternative shared network."""
import json
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.data import UnifiedDataset, collate
from src.yolo_joint import YOLOJointNet, YOLOJointLoss, decode_yolo, yolo_targets
from src.metrics import to_original_boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--init-detector', type=Path,
                        default=Path(__file__).resolve().parents[2]/'weights/yolo11s_course_80ep.pt')
    args = parser.parse_args()
    if not args.init_detector.is_file():
        parser.error(f'找不到课程初始化权重：{args.init_detector}；请提供总包weights目录或 --init-detector。')
    torch.set_num_threads(4); torch.manual_seed(42)
    net = YOLOJointNet(init_detector=args.init_detector)
    classifier = list(net.class_head.parameters())
    detector_classifier = list(net.encoder.model[-1].cv3.parameters())
    assert len(classifier) == len(detector_classifier)
    assert all(a.data_ptr() != b.data_ptr() and torch.equal(a, b)
               for a, b in zip(classifier, detector_classifier))
    split = json.loads(Path('artifacts/split_manifest.json').read_text(encoding='utf-8'))
    dataset = UnifiedDataset('data', ids=split['train_ids'], imgsz=128)
    batch = collate([dataset[0], dataset[1]])
    calls = [0]
    def count(module, inputs, output):
        calls[0] += 1
    handle = net.encoder.model[0].register_forward_hook(count)
    net.train()
    result = net(batch['images']); assert calls == [1]
    assert torch.allclose(result['classification'], result['detection']['scores'].amax(dim=2), atol=1e-5)
    assert result['classification'].shape == (2, 10) and result['segmentation'].shape == (2, 11, 128, 128)
    criterion = YOLOJointLoss(net)
    loss, parts = criterion(result, batch)
    norms = {}
    shared = net.encoder.model[0].conv.weight
    for name in ['classification', 'detection', 'segmentation']:
        gradient = torch.autograd.grad(parts[name], shared, retain_graph=True)[0]
        norms[name] = float(gradient.norm()); assert torch.isfinite(gradient).all() and norms[name] > 0
    assert torch.autograd.grad(parts['classification'], detector_classifier[0], retain_graph=True,
                               allow_unused=True)[0] is None
    assert torch.autograd.grad(parts['detection'], classifier[0], retain_graph=True,
                               allow_unused=True)[0] is None
    before = shared.detach().clone()
    opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=1e-5)
    opt.zero_grad(); loss.backward(); opt.step()
    assert not torch.equal(shared, before)
    assert any(not torch.equal(a, b) for a, b in zip(classifier, detector_classifier))
    target = yolo_targets(batch, torch.device('cpu'))
    assert torch.all(target['bboxes'] >= 0) and torch.all(target['bboxes'] <= 1)
    assert not net.encoder.model[-1].dfl.conv.weight.requires_grad
    handle.remove(); net.eval()
    with torch.no_grad():
        result = net(batch['images'])
        decoded = decode_yolo(result['detection'], [t['metadata'] for t in batch['targets']])
        eval_loss, eval_parts = criterion(result, batch)
        assert torch.isfinite(eval_loss) and torch.isfinite(eval_parts['detection'])
        half_raw = {k: [f.half() for f in value] if isinstance(value, list) else value.half()
                    for k, value in result['detection'][1].items()}
        half_result = {**result, 'detection': (result['detection'][0].half(), half_raw)}
        _, half_parts = criterion(half_result, batch)
        assert half_parts['detection'].dtype == torch.float32 and torch.isfinite(half_parts['detection'])
    assert len(decoded) == 2 and all(d.shape[1] == 6 and torch.isfinite(torch.from_numpy(d)).all() for d in decoded)
    from ultralytics.utils.nms import non_max_suppression
    reference = non_max_suppression(result['detection'][0].clone(), conf_thres=.001,
                                    iou_thres=.6, nc=10, multi_label=False, max_det=300)
    for ours, other, target in zip(decoded, reference, batch['targets']):
        other = other.cpu().numpy()
        other[:, :4] = to_original_boxes(other[:, :4], target['metadata'])
        other = other[(other[:, 2] > other[:, 0]) & (other[:, 3] > other[:, 1])]
        assert ours.shape == other.shape
        assert torch.allclose(torch.from_numpy(ours), torch.from_numpy(other), atol=1e-4)
    rebuilt = YOLOJointNet(architecture=net.architecture)
    rebuilt.load_state_dict(net.state_dict(), strict=True)
    rebuilt.eval()
    with torch.no_grad():
        again = rebuilt(batch['images'])
    assert torch.allclose(result['classification'], again['classification'], atol=1e-6)
    assert torch.allclose(result['segmentation'], again['segmentation'], atol=1e-6)
    assert torch.allclose(result['detection'][0], again['detection'][0], atol=1e-5)
    print(json.dumps({'status': 'PASS_ENGINEERING_ONLY', 'actual_train_ids': dataset.ids[:2],
                      'one_encoder_forward_for_three_tasks': True,
                      'three_task_shared_stem_gradient_norms': norms,
                      'joint_optimizer_changed_shared_stem': True,
                      'classification_towers_independent_storage_with_same_initialization': True,
                      'task_heads_independent_gradients_and_diverge_after_joint_step': True,
                      'parameters': sum(p.numel() for p in net.parameters()),
                      'self_contained_yaml_rebuild_and_strict_load': True,
                      'eval_tuple_loss_and_half_predictions_fp32_detection_loss': True,
                      'not_model_performance': True}, indent=2))


if __name__ == '__main__':
    main()
