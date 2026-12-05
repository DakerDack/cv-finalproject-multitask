"""Full three-task validation of the one globally selected fusion on all six runs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'research/20261205'
OUT = BASE/'fusion_evaluations'
OUT.mkdir(exist_ok=False)
state = {'status': 'RUNNING', 'results': [], 'started_unix': time.time(),
         'global_config': {'imgsz': 640, 'classification_detection_logit_mix_beta': .75,
                           'detection_image_prior_alpha': 0., 'segmentation_background_bias': 1.,
                           'segmentation_image_prior_gamma': 1.}}


def save():
    state['updated_unix'] = time.time()
    (OUT/'execution.json').write_text(json.dumps(state, indent=2), encoding='utf-8')


try:
    while len(state['results']) < 6:
        raw = json.loads((BASE/'confirmed_evaluations_v2/execution.json').read_text(encoding='utf-8'))
        assert raw['status'] != 'FAILED', 'Inspect the raw evaluator failure before proceeding'
        done = {r['run_name'] for r in state['results']}
        for record in raw['results']:
            if not record['group'].startswith('yolo') or record['run_name'] in done or 'fixed_inference_metrics' not in record:
                continue
            name = record['run_name']; folder = OUT/name; folder.mkdir()
            source = ROOT/'outputs'/name/'best_joint.pt'
            assert hashlib.sha256(source.read_bytes()).hexdigest() == record['source_sha256']
            checkpoint = torch.load(source, map_location='cpu', weights_only=False)
            assert checkpoint['config']['imgsz'] == 640
            derived = {'model': checkpoint['model'], 'best_epoch': checkpoint.get('best_epoch'),
                       'config': {**checkpoint['config'], **state['global_config']},
                       'inference_derivation': {'source_sha256': record['source_sha256'], 'changed_model_tensors': 0,
                           'selection': 'research/20261205/CLASSIFICATION_FUSION_SELECTION.md'}}
            path = folder/'fixed_fusion.pt'; torch.save(derived, path)
            reload = torch.load(path, map_location='cpu', weights_only=False)
            assert reload['model'].keys() == checkpoint['model'].keys()
            assert all(torch.equal(v, reload['model'][k]) for k, v in checkpoint['model'].items())
            del checkpoint, derived, reload
            state['current_run'] = name; save()
            command = [sys.executable, '-u', 'scripts/evaluate_yolo_joint.py', '--checkpoint', str(path),
                       '--output', str(folder/'evaluation'), '--device', 'cpu', '--batch-size', '1']
            with (folder/'evaluation.log').open('x', encoding='utf-8') as log:
                log.write(json.dumps(command)+'\n'); log.flush()
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            assert result.returncode == 0, 'Retained failed full fusion evaluation'
            metrics = json.loads((folder/'evaluation/metrics.json').read_text(encoding='utf-8'))
            assert metrics['validation_images'] == 117 and metrics['backbone_forward_calls'] == 117
            assert all(abs(metrics[k]-record['fixed_inference_metrics'][k]) < 1e-10 for k in
                       ['detection_map50', 'segmentation_miou']), 'Changing class readout must not alter det/seg'
            state['results'].append({'run_name': name, 'source_sha256': record['source_sha256'],
                'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'evaluation': str(folder/'evaluation'), 'model_tensors_changed': 0,
                'raw_metrics': record['raw_metrics'], 'seg_only_fixed_metrics': record['fixed_inference_metrics'],
                'fixed_fusion_metrics': {k: metrics[k] for k in ['classification_map', 'detection_map50', 'segmentation_miou']}})
            save(); print('FULL_FUSION_VALIDATED', name, state['results'][-1]['fixed_fusion_metrics'], flush=True)
        if len(state['results']) < 6:
            time.sleep(45)
    state['status'] = 'COMPLETE'; state.pop('current_run', None)
except Exception as exc:
    state.update(status='FAILED', error=repr(exc)); raise
finally:
    save()
