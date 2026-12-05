"""Independently validate completed registered runs on CPU while GPU work proceeds."""
import hashlib
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'research/20261205'
parser = argparse.ArgumentParser()
parser.add_argument('--point', choices=['best', 'last'], default='best')
args = parser.parse_args()
OUT = BASE/('confirmed_last_evaluations_v2' if args.point == 'last' else 'confirmed_evaluations_v2')
OUT.mkdir(exist_ok=False)
GROUPS = ['loss_ablation', 'yolo_exploration', 'yolo_confirmation', 'performance_exploration', 'performance_confirmation']
state = {'status': 'RUNNING', 'results': [], 'started_unix': time.time()}
existing = {'research_20261205_loss111_s42': BASE/'evaluation_loss111_s42',
            'research_20261205_yolojoint_loss111_s42': BASE/'evaluation_yolo111_s42_interim',
            'research_20261205_yolojoint_loss312_s42': BASE/'evaluation_yolo312_s42_meanbest',
            'research_20261205_perf_none_s42': BASE/'evaluation_perf_none_s42',
            'research_20261205_perf_rot90_s42': BASE/'evaluation_perf_rot90_s42'}
if args.point == 'last':
    existing = {'research_20261205_loss111_s42': BASE/'confirmed_last_evaluations/research_20261205_loss111_s42/raw'}
KEYS = ['classification_map', 'detection_map50', 'segmentation_miou']


def save():
    state['updated_unix'] = time.time()
    (OUT/'execution.json').write_text(json.dumps(state, indent=2), encoding='utf-8')


def run(folder, label, command):
    with (folder/(label+'.log')).open('x', encoding='utf-8') as log:
        log.write(json.dumps([sys.executable, *command])+'\n'); log.flush()
        result = subprocess.run([sys.executable, '-u', *command], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT)
    assert result.returncode == 0, f'Retained failed {label}: {folder}'


def evaluate(row, group):
    name = row['run_name']; folder = OUT/name; folder.mkdir()
    source = ROOT/'outputs'/name/('last_evaluation.pt' if args.point == 'last' and group.startswith('performance') else
                                'last_joint.pt' if args.point == 'last' else 'best_joint.pt')
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if args.point == 'best':
        assert source_sha == row['checkpoint_sha256']
    yolo = group.startswith('yolo')
    evaluator = 'scripts/evaluate_yolo_joint.py' if yolo else 'scripts/evaluate.py'
    raw = existing.get(name, folder/'raw')
    state['current_run'] = name; save()
    if name not in existing:
        run(folder, 'raw', [evaluator, '--checkpoint', str(source), '--output', str(raw), '--device', 'cpu', '--batch-size', '1'])
    metrics = json.loads((raw/'metrics.json').read_text(encoding='utf-8'))
    # The native JSON safe() serializes bool as int; False/0 both mean no test data.
    assert metrics['validation_images'] == 117 and metrics['test_data_used'] == False
    if metrics['checkpoint_sha256'] != source_sha:
        # Historical independent evaluation may use an immutable epoch copy.
        original = torch.load(source, map_location='cpu', weights_only=False)['model']
        evaluated = torch.load(metrics['checkpoint'], map_location='cpu', weights_only=False)['model']
        assert original.keys() == evaluated.keys() and all(torch.equal(v, evaluated[k]) for k, v in original.items())
        del original, evaluated
    expected = row['best_metrics'] if args.point == 'best' else dict(zip(KEYS,
        [float(row['last_metrics'][k]) for k in ['val_cls_mAP', 'val_det_mAP50', 'val_seg_mIoU']]))
    if args.point == 'last':
        assert metrics['checkpoint_epoch'] == int(row['last_metrics']['epoch']), 'Fixed-last must match the full completed budget'
    difference = [metrics[k]-expected[k] for k in KEYS]
    record = {'run_name': name, 'group': group, 'selection_point': args.point, 'source_sha256': source_sha,
              'raw_evaluation': str(raw), 'raw_metrics': {k: metrics[k] for k in KEYS},
              'cpu_minus_training_gpu': difference,
              'agreement_within_0.001': max(map(abs, difference)) < .001,
              'raw_reused_existing_evidence': name in existing}
    state['results'].append(record); save()
    assert record['agreement_within_0.001'], 'Investigate large independent evaluation discrepancy'
    if not (raw/'error_analysis.json').exists():
        run(folder, 'error_analysis', ['scripts/analyze_errors.py', '--evaluation', str(raw)])
    if yolo:
        checkpoint = torch.load(source, map_location='cpu', weights_only=False)
        derived = {'model': checkpoint['model'], 'epoch': checkpoint.get('best_epoch', checkpoint.get('epoch')),
                   'config': {**checkpoint['config'], 'detection_image_prior_alpha': 0.,
                              'segmentation_image_prior_gamma': 1., 'segmentation_background_bias': 1.,
                              'classification_detection_logit_mix_beta': .75 if args.point == 'last' else 0.},
                   'inference_derivation': {'source_sha256': source_sha, 'changed_model_tensors': 0,
                       'selection_record': 'research/20261205/INFERENCE_SELECTION_SEED42.md'}}
        path = folder/'fixed_inference.pt'; torch.save(derived, path)
        reloaded = torch.load(path, map_location='cpu', weights_only=False)
        assert reloaded['model'].keys() == checkpoint['model'].keys()
        assert all(torch.equal(v, reloaded['model'][k]) for k, v in checkpoint['model'].items())
        del reloaded, derived, checkpoint
        calibrated = folder/'fixed_inference'
        run(folder, 'fixed_inference', [evaluator, '--checkpoint', str(path), '--output', str(calibrated), '--device', 'cpu', '--batch-size', '1'])
        fixed = json.loads((calibrated/'metrics.json').read_text(encoding='utf-8'))
        unchanged = KEYS[:2] if args.point == 'best' else ['detection_map50']
        assert all(abs(fixed[k]-metrics[k]) < 1e-10 for k in unchanged), 'Unexpected change to an unmodified task'
        record['fixed_inference_metrics'] = {k: fixed[k] for k in KEYS}
        record['fixed_inference_evaluation'] = str(calibrated)
        record['fixed_inference_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        run(folder, 'fixed_error_analysis', ['scripts/analyze_errors.py', '--evaluation', str(calibrated)])
        if not (raw/'localization_profile.json').exists():
            run(folder, 'localization_profile', ['scripts/detection_iou_profile.py', '--evaluation', str(raw)])
    save()
    print('VALIDATED', name, record['raw_metrics'], flush=True)


try:
    while True:
        complete = True
        for group in GROUPS:
            path = BASE/group/'execution.json'
            if not path.exists():
                complete = False; continue
            receipt = json.loads(path.read_text(encoding='utf-8'))
            assert receipt['status'] != 'FAILED', f'GPU stage failed: {group}'
            complete &= receipt['status'] == 'COMPLETE'
            done = {r['run_name'] for r in state['results']}
            for row in receipt['results']:
                if 'best_metrics' in row and row['run_name'] not in done:
                    evaluate(row, group)
        if complete:
            state['status'] = 'COMPLETE'; state.pop('current_run', None); break
        save(); time.sleep(45)
except Exception as exc:
    state.update(status='FAILED', error=repr(exc)); raise
finally:
    save()
