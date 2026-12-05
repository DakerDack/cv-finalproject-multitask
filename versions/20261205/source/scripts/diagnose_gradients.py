"""Training-only task-gradient diagnostic; never optimizes or freezes a model.

The candidate checkpoint is copied to a new immutable-by-protocol directory.
Evaluation mode keeps BN buffers/dropout fixed during separate task gradients.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data import CLASS_NAMES, UnifiedDataset, collate
from src.losses import JointLoss
from src.model import UnifiedMultiTaskNet

ROOT = Path(__file__).resolve().parents[1]
TASKS = ('classification', 'detection', 'segmentation')


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024*1024), b''):
            result.update(part)
    return result.hexdigest()


def snapshot_checkpoint(source, destination):
    before = source.stat()
    destination.mkdir(parents=True, exist_ok=False)
    target = destination/'candidate_joint.pt'
    shutil.copyfile(source, target)
    after = source.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise RuntimeError('Source checkpoint changed during copying; this snapshot must not be used')
    checkpoint = torch.load(target, map_location='cpu', weights_only=False)
    assert 'model' in checkpoint and 'config' in checkpoint
    return target, checkpoint, sha256(target)


def select_training_images(dataset):
    selected = []
    covered = set()
    for category in range(1, 11):
        if category in covered:
            continue
        candidates = [iid for iid in dataset.ids if category in dataset.class_map[iid]]
        if not candidates:
            raise ValueError(f'Training subset lacks {CLASS_NAMES[category-1]}')
        # First fixed train ID containing this class; no validation or model score used.
        iid = candidates[0]
        if iid not in selected:
            selected.append(iid)
        covered.update(dataset.class_map[iid])
    assert len(selected) <= 10 and covered == set(range(1, 11))
    return selected


def main(args):
    if args.output.exists():
        raise FileExistsError(f'Use another --output to preserve prior evidence: {args.output}')
    torch.set_num_threads(4)
    manifest = json.loads(args.split_file.read_text(encoding='utf-8-sig'))
    train_ids, val_ids = set(manifest['train_ids']), set(manifest['val_ids'])
    assert len(train_ids) == 468 and len(val_ids) == 117 and train_ids.isdisjoint(val_ids)
    label_dataset = UnifiedDataset(args.data_root, 'train', manifest['train_ids'], imgsz=384)
    ids = select_training_images(label_dataset)
    assert set(ids) <= train_ids and set(ids).isdisjoint(val_ids)
    snapshot_root = ROOT/'artifacts/diagnostic_candidate'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    snapshot, checkpoint, checkpoint_hash = snapshot_checkpoint(args.checkpoint, snapshot_root)
    config = checkpoint['config']
    assert int(config['imgsz']) == 384, 'This diagnostic is specified at the current 384-pixel training size'
    if config.get('split_sha256'):
        assert config['split_sha256'] == sha256(args.split_file), 'Candidate used a different split'
    dataset = UnifiedDataset(args.data_root, 'train', ids, imgsz=384)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate)
    assert len(loader) <= 6
    device = torch.device('cuda:0' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    net = UnifiedMultiTaskNet(pretrained=False, fpn_channels=config.get('fpn_channels', 96),
                             detector=config.get('detector', 'center')).to(device).eval()
    net.load_state_dict(checkpoint['model'], strict=True)
    weights = dict(zip(TASKS, [float(config.get(k, 1.)) for k in
                               ('cls_weight', 'det_weight', 'seg_weight')]))
    criterion = JointLoss(cls_weight=weights['classification'], det_weight=weights['detection'],
                          seg_weight=weights['segmentation'])
    layers = {name: list(getattr(net.backbone, name).parameters()) for name in ('layer2', 'layer4')}
    parameters = [parameter for values in layers.values() for parameter in values]
    rows = []
    started = time.perf_counter()
    for index, batch in enumerate(loader):
        output = net(batch['images'].to(device))
        total, parts = criterion(output, batch)
        if not torch.isfinite(total):
            raise FloatingPointError('Candidate produces a non-finite diagnostic loss')
        row = {'batch': index+1, 'image_ids': [target['image_id'] for target in batch['targets']],
               'joint_loss': float(total.detach()), 'tasks': {}}
        for task_index, task in enumerate(TASKS):
            gradients = torch.autograd.grad(parts[task], parameters, retain_graph=task_index < 2,
                                            allow_unused=True)
            gradient_stats = {}
            cursor = 0
            for layer, layer_parameters in layers.items():
                values = gradients[cursor:cursor+len(layer_parameters)]
                cursor += len(layer_parameters)
                valid = [gradient.detach().float() for gradient in values if gradient is not None]
                assert valid and all(torch.isfinite(gradient).all() for gradient in valid), (task, layer)
                l2 = float(torch.stack([gradient.square().sum() for gradient in valid]).sum().sqrt())
                l1 = float(torch.stack([gradient.abs().sum() for gradient in valid]).sum())
                assert l2 > 0, f'{task} does not reach shared {layer}'
                gradient_stats[layer] = {'L2': l2, 'L1': l1, 'weighted_L2': l2*weights[task],
                                         'gradient_tensors': len(valid),
                                         'unused_parameter_tensors': len(values)-len(valid)}
            row['tasks'][task] = {'unweighted_loss': float(parts[task].detach()),
                                  'configured_weight': weights[task], 'gradients': gradient_stats}
        rows.append(row)
        print(json.dumps({'batch': row['batch'], 'image_ids': row['image_ids'],
                          'layer4_gradient_L2': {task: row['tasks'][task]['gradients']['layer4']['L2']
                                                for task in TASKS}}, ensure_ascii=False), flush=True)
    # No optimizer exists; eval mode must also preserve every parameter and buffer.
    changed = [name for name, value in net.state_dict().items()
               if not torch.equal(value.detach().cpu(), checkpoint['model'][name].cpu())]
    assert not changed, f'Diagnostic changed model state: {changed}'
    assert sha256(snapshot) == checkpoint_hash, 'Diagnostic snapshot changed'
    summary = {}
    for task in TASKS:
        task_summary = {'mean_unweighted_loss': float(np.mean([r['tasks'][task]['unweighted_loss'] for r in rows]))}
        for layer in layers:
            values = [r['tasks'][task]['gradients'][layer]['L2'] for r in rows]
            task_summary[layer] = {'mean_L2': float(np.mean(values)), 'median_L2': float(np.median(values)),
                                   'min_L2': float(np.min(values)), 'max_L2': float(np.max(values))}
        summary[task] = task_summary
    suggestions = {}
    for task in ('classification', 'segmentation'):
        # A bounded heuristic to propose an ablation, not a claimed optimal balance.
        ratios = [summary['detection'][layer]['mean_L2']*weights['detection'] /
                  max(summary[task][layer]['mean_L2']*weights[task], 1e-12) for layer in layers]
        reference_ratio = float(np.sqrt(np.prod(ratios)))
        multiplier = float(np.clip(reference_ratio, 1., 3.))
        suggestions[task] = {'detector_to_task_weighted_gradient_ratio_geomean': reference_ratio,
                              'suggested_multiplier_from_current': multiplier,
                              'suggested_candidate_loss_weight': weights[task]*multiplier,
                              'interpretation': 'Bounded training-only gradient-scale heuristic; validate all three metrics before accepting. No training was started.'}
    report = {
        'status': 'PASS_DIAGNOSTIC_ONLY',
        'generated_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'not_final_model_freeze': True, 'not_generalization_or_performance_evidence': True,
        'source_checkpoint': str(args.checkpoint.resolve()), 'diagnostic_snapshot': str(snapshot),
        'snapshot_sha256': checkpoint_hash, 'candidate_epoch': checkpoint.get('best_epoch', checkpoint.get('epoch')),
        'candidate_recorded_validation': checkpoint.get('validation'),
        'source_config': config, 'split_sha256': sha256(args.split_file),
        'training_image_ids': ids, 'classes_covered': list(CLASS_NAMES), 'batches': len(rows), 'batch_size': 2,
        'device': str(device), 'model_mode': 'eval', 'precision': 'float32 without autocast',
        'procedure': 'One shared forward per batch; each unweighted task loss separately differentiated with respect to identical layer2/layer4 parameters; no optimizer, update or test/validation input.',
        'model_state_tensors_changed': changed, 'elapsed_seconds_under_shared_GPU_load': time.perf_counter()-started,
        'peak_own_process_cuda_allocated_mb': torch.cuda.max_memory_allocated()/2**20 if device.type == 'cuda' else 0,
        'per_batch': rows, 'summary': summary, 'candidate_weight_suggestions': suggestions,
        'limitations': ['At most ten deterministic training images; gradient norms depend on class content, loss definition, layer and eval-mode batch normalization.',
                       'This does not measure gradient direction conflict or prove that equal task norms optimize validation performance.',
                       'Concurrent training makes diagnostic runtime unsuitable for fair architecture speed comparison.',
                       'Recommendations only define a possible ablation; do not replace fixed-validation three-task selection or reduce detector weight automatically.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (snapshot_root/'snapshot_provenance.json').write_text(json.dumps({
        'source_checkpoint': str(args.checkpoint.resolve()), 'sha256': checkpoint_hash,
        'purpose': 'Training-only diagnostic copy, not a final freeze; preserve without overwrite.',
        'diagnostic_report': str(args.output.resolve())}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'candidate_epoch': report['candidate_epoch'],
                      'summary': summary, 'suggestions': suggestions}, ensure_ascii=False, indent=2))
    print('Evidence:', args.output.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'outputs/joint_fcos_p2_60_v1/best_joint.pt')
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--split-file', type=Path, default=ROOT/'artifacts/split_manifest.json')
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/gradient_balance_diagnostic.json')
    parser.add_argument('--device', default='auto')
    main(parser.parse_args())
