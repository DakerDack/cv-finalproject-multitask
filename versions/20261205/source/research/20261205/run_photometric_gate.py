"""Run one registered HSV candidate after the main queue; repeat only if gated."""
import json
from pathlib import Path
import subprocess
import sys
import time
import hashlib
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'research/20261205'
OUT = BASE/'photometric_gate_v2'
OUT.mkdir(exist_ok=False)
state = {'status': 'WAITING_MAIN_QUEUE', 'started_unix': time.time(), 'stages': []}


def save():
    state['updated_unix'] = time.time()
    (OUT/'execution.json').write_text(json.dumps(state, indent=2), encoding='utf-8')


def run(name, plan):
    state['status'] = 'RUNNING_'+name; save()
    with (OUT/(name+'.log')).open('x', encoding='utf-8') as log:
        result = subprocess.run([sys.executable, '-u', 'scripts/run_performance_plan.py', '--plan', str(plan)],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    state['stages'].append({'name': name, 'exit_code': result.returncode})
    assert result.returncode == 0, 'Retained failed photometric study stage'


try:
    save()
    while True:
        receipt = json.loads((BASE/'serial_queue/execution.json').read_text(encoding='utf-8'))
        assert receipt['status'] != 'FAILED', 'Inspect main queue before new experiments'
        if receipt['status'] == 'COMPLETE':
            break
        time.sleep(45)
    run('exploration', BASE/'photometric_plan.json')
    baseline = json.loads((BASE/'yolo_exploration/execution.json').read_text(encoding='utf-8'))['results'][1]['best_metrics']
    candidate = json.loads((BASE/'photometric_exploration/execution.json').read_text(encoding='utf-8'))['results'][0]['best_metrics']
    keys = ['classification_map', 'detection_map50', 'segmentation_miou']
    differences = {k: candidate[k]-baseline[k] for k in keys}
    raw_passed = all(v >= 0 for v in differences.values()) and max(differences[k] for k in keys[1:]) >= .002
    run_path = ROOT/'outputs/research_20261205_yolojoint_hsv312_s42'
    source = run_path/'best_joint.pt'
    cp = torch.load(source, map_location='cpu', weights_only=False)
    derived = {'model': cp['model'], 'best_epoch': cp['best_epoch'],
               'config': {**cp['config'], 'classification_detection_logit_mix_beta': .75,
                          'detection_image_prior_alpha': 0., 'segmentation_background_bias': 1.,
                          'segmentation_image_prior_gamma': 1.}}
    fixed_path = OUT/'candidate_fixed.pt'; torch.save(derived, fixed_path)
    checked = torch.load(fixed_path, map_location='cpu', weights_only=False)
    assert all(torch.equal(v, checked['model'][k]) for k, v in cp['model'].items())
    del cp, derived, checked
    for label, checkpoint in [('raw', source), ('fixed', fixed_path)]:
        command = [sys.executable, '-u', 'scripts/evaluate_yolo_joint.py', '--checkpoint', str(checkpoint),
                   '--output', str(OUT/label), '--device', 'cpu', '--batch-size', '1']
        with (OUT/(label+'_evaluation.log')).open('x', encoding='utf-8') as log:
            log.write(json.dumps(command)+'\n'); log.flush()
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        assert result.returncode == 0, 'Retained independent HSV evaluation failure'
    fixed = json.loads((OUT/'fixed/metrics.json').read_text(encoding='utf-8'))
    control_path = BASE/'fusion_evaluations/research_20261205_yolojoint_loss312_s42/evaluation/metrics.json'
    control = json.loads(control_path.read_text(encoding='utf-8'))
    fixed_difference = {k: fixed[k]-control[k] for k in keys}
    fixed_passed = all(v >= -1e-12 for v in fixed_difference.values()) and max(fixed_difference[k] for k in keys[1:]) >= .002
    passed = raw_passed or fixed_passed
    state.update(raw_best_minus_control=differences, raw_gate_passed=raw_passed,
                 fixed_candidate_minus_control=fixed_difference, fixed_gate_passed=fixed_passed,
                 fixed_candidate={k: fixed[k] for k in keys}, fixed_control={k: control[k] for k in keys},
                 candidate_fixed_sha256=hashlib.sha256(fixed_path.read_bytes()).hexdigest(),
                 model_tensors_changed=0, continuation_gate_passed=passed,
                 gate_amendment='research/20261205/PHOTOMETRIC_GATE_AMENDMENT.md')
    save(); print('CONTINUATION_GATE', passed, differences, flush=True)
    if passed:
        run('confirmation', BASE/'photometric_confirmation_plan.json')
    state['status'] = 'COMPLETE_REPEATED' if passed else 'COMPLETE_NEGATIVE_EXPLORATION_NOT_REPEATED'
except Exception as exc:
    state.update(status='FAILED', error=repr(exc)); raise
finally:
    save()
