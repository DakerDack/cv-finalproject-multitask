"""Course-only weighted CE after existing queues; repeat only at a fixed gate."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'research/20261205'
OUT = BASE/'segmentation_balance_gate'
OUT.mkdir(exist_ok=False)
KEYS = ['classification_map', 'detection_map50', 'segmentation_miou']
state = {'status': 'WAITING_PHOTOMETRIC_QUEUE', 'started_unix': time.time(), 'stages': []}


def save():
    state['updated_unix'] = time.time()
    (OUT/'execution.json').write_text(json.dumps(state, indent=2), encoding='utf-8')


def run(name, plan):
    state['status'] = 'RUNNING_'+name; save()
    with (OUT/(name+'.log')).open('x', encoding='utf-8') as log:
        result = subprocess.run([sys.executable, '-u', 'scripts/run_performance_plan.py', '--plan', str(plan)],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    state['stages'].append({'name': name, 'exit_code': result.returncode})
    assert result.returncode == 0, 'Retained failed weighted CE training'


def evaluate(run_name, point):
    source = ROOT/'outputs'/run_name/(('best' if point == 'best' else 'last')+'_joint.pt')
    out = OUT/run_name/point; out.mkdir(parents=True, exist_ok=False)
    cp = torch.load(source, map_location='cpu', weights_only=False)
    cfg = {**cp['config'], 'classification_detection_logit_mix_beta': .75,
           'detection_image_prior_alpha': 0., 'segmentation_background_bias': 1.,
           'segmentation_image_prior_gamma': 1., 'classification_temperature': 1.}
    derived = out/'fixed.pt'
    torch.save({'model': cp['model'], 'config': cfg, 'best_epoch': cp.get('best_epoch', cp.get('epoch'))}, derived)
    checked = torch.load(derived, map_location='cpu', weights_only=False)
    assert cp['model'].keys() == checked['model'].keys()
    assert all(torch.equal(v, checked['model'][k]) for k, v in cp['model'].items())
    assert all(v.isfinite().all() for v in cp['model'].values())
    del cp, checked
    row = {'run_name': run_name, 'point': point, 'source': str(source), 'model_tensors_changed': 0,
           'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'evaluations': {}}
    for label, checkpoint in [('raw', source), ('fixed', derived)]:
        command = [sys.executable, '-u', 'scripts/evaluate_yolo_joint.py', '--checkpoint', str(checkpoint),
                   '--output', str(out/label), '--device', 'cpu', '--batch-size', '1']
        with (out/(label+'.log')).open('x', encoding='utf-8') as log:
            log.write(json.dumps(command)+'\n'); log.flush()
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        assert result.returncode == 0, 'Retained independent weighted CE evaluation failure'
        m = json.loads((out/label/'metrics.json').read_text(encoding='utf-8'))
        assert m['validation_images'] == 117 and m['backbone_forward_calls'] == 117 and m['test_data_used'] in [False, 0]
        row['evaluations'][label] = {k: m[k] for k in KEYS}
    return row


try:
    save()
    while True:
        receipt = json.loads((BASE/'photometric_gate_v2/execution.json').read_text())
        assert receipt['status'] != 'FAILED', 'Inspect existing queue failure before starting another'
        if receipt['status'] in ['COMPLETE_REPEATED', 'COMPLETE_NEGATIVE_EXPLORATION_NOT_REPEATED']:
            break
        time.sleep(45)
    run('exploration', BASE/'segmentation_balance_exploration_plan.json')
    candidate = evaluate('research_20261205_yolojoint_balanced312_s42', 'best')
    state['evaluated'] = [candidate]; save()
    control = json.loads((BASE/'fusion_evaluations/research_20261205_yolojoint_loss312_s42/evaluation/metrics.json').read_text())
    delta = {k: candidate['evaluations']['fixed'][k]-control[k] for k in KEYS}
    passed = all(v >= -1e-12 for v in delta.values()) and max(delta[k] for k in KEYS[1:]) >= .002
    state.update(fixed_candidate_minus_control=delta, continuation_gate_passed=passed); save()
    print('CONTINUATION_GATE', passed, delta, flush=True)
    if passed:
        run('confirmation', BASE/'segmentation_balance_confirmation_plan.json')
    for seed in ([42, 43, 44] if passed else [42]):
        name = f'research_20261205_yolojoint_balanced312_s{seed}'
        for point in ['best', 'last']:
            if seed == 42 and point == 'best':
                continue
            state['evaluated'].append(evaluate(name, point)); save()
    state['status'] = 'COMPLETE_REPEATED' if passed else 'COMPLETE_NEGATIVE_EXPLORATION_NOT_REPEATED'
except Exception as exc:
    state.update(status='FAILED', error=repr(exc)); raise
finally:
    save()
