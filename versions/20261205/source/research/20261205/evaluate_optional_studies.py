"""Independent best/last and raw/fixed evaluation of the gated training studies."""
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'research/20261205'
OUT = BASE/'optional_evaluations'
OUT.mkdir(exist_ok=False)
KEYS = ['classification_map', 'detection_map50', 'segmentation_miou']
FIXED = {'classification_detection_logit_mix_beta': .75, 'detection_image_prior_alpha': 0.,
         'segmentation_background_bias': 1., 'segmentation_image_prior_gamma': 1., 'classification_temperature': 1.}
GATES = {'photometric': 'photometric_gate_v2', 'segmentation_balance': 'segmentation_balance_gate'}
state = {'status': 'WAITING_GATED_STUDIES', 'results': [], 'started_unix': time.time()}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save():
    state['updated_unix'] = time.time()
    (OUT/'execution.json').write_text(json.dumps(state, indent=2), encoding='utf-8')


def execute(command, log):
    with log.open('x', encoding='utf-8') as f:
        f.write(json.dumps(command)+'\n'); f.flush()
        result = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    assert result.returncode == 0, f'Retained optional evaluation failure: {log}'


def evaluate(study, run, point):
    name = run['run_name']; folder = OUT/name/point
    folder.mkdir(parents=True, exist_ok=False)
    source = ROOT/'outputs'/name/(point+'_joint.pt')
    cp = torch.load(source, map_location='cpu', weights_only=False)
    epoch = cp.get('best_epoch', cp.get('epoch'))
    assert point != 'last' or epoch == run['epochs']
    paths = {}
    if study == 'photometric' and run['seed'] == 42 and point == 'best':
        paths = {label: BASE/GATES[study]/label for label in ['raw', 'fixed']}
    elif study == 'segmentation_balance':
        paths = {label: BASE/GATES[study]/name/point/label for label in ['raw', 'fixed']}
    row = {'study': study, 'run_name': name, 'seed': run['seed'], 'point': point, 'epoch': epoch,
           'source_sha256': sha(source), 'model_tensors_changed': 0}
    for label in ['raw', 'fixed']:
        directory = paths.get(label, folder/label)
        if not directory.exists():
            target = source
            if label == 'fixed':
                target = folder/'fixed.pt'
                torch.save({'model': cp['model'], 'config': {**cp['config'], **FIXED}, 'best_epoch': epoch}, target)
                stored = torch.load(target, map_location='cpu', weights_only=False)
                assert all(torch.equal(v, stored['model'][k]) for k, v in cp['model'].items())
                del stored
            execute([sys.executable,'-u','scripts/evaluate_yolo_joint.py','--checkpoint',str(target),
                     '--output',str(directory),'--device','cpu','--batch-size','1'], folder/(label+'.log'))
        metrics = read(directory/'metrics.json')
        assert metrics['validation_images'] == metrics['backbone_forward_calls'] == 117
        assert metrics['test_data_used'] in [False, 0] and metrics['checkpoint_epoch'] == epoch
        assert metrics['config']['run_name'] == name
        tested = torch.load(metrics['checkpoint'], map_location='cpu', weights_only=False)
        assert sha(metrics['checkpoint']) == metrics['checkpoint_sha256']
        assert tested['model'].keys() == cp['model'].keys()
        assert all(torch.equal(v, tested['model'][k]) for k, v in cp['model'].items())
        del tested
        for key, value in FIXED.items():
            default = 1. if key == 'classification_temperature' else 0.
            assert float(metrics['config'].get(key, default)) == (value if label == 'fixed' else default)
        row[label+'_evaluation'] = str(directory)
        row[label+'_metrics'] = {k: metrics[k] for k in KEYS}
        if not (directory/'error_analysis.json').exists():
            execute([sys.executable,'scripts/analyze_errors.py','--evaluation',str(directory)], folder/(label+'_errors.log'))
    assert row['raw_metrics']['detection_map50'] == row['fixed_metrics']['detection_map50']
    state['results'].append(row); save()
    print('VALIDATED', name, point, row['fixed_metrics'], flush=True)


try:
    save()
    while True:
        gates = {name: read(BASE/path/'execution.json') for name, path in GATES.items()}
        assert all(g['status'] != 'FAILED' for g in gates.values())
        if all(g['status'] in ['COMPLETE_REPEATED','COMPLETE_NEGATIVE_EXPLORATION_NOT_REPEATED'] for g in gates.values()):
            break
        time.sleep(45)
    state['status'] = 'RUNNING'; save()
    for study, gate in gates.items():
        runs = []
        for phase in ['exploration', 'confirmation']:
            path = BASE/(study+'_'+phase)/'execution.json'
            if path.exists():
                receipt = read(path); assert receipt['status'] == 'COMPLETE'
                runs.extend(receipt['results'])
        assert sorted(run['seed'] for run in runs) == ([42,43,44] if gate['continuation_gate_passed'] else [42])
        for run in runs:
            for point in ['best','last']:
                evaluate(study, run, point)
    summaries = {}
    for study in gates:
        group = [r for r in state['results'] if r['study'] == study]
        summaries[study] = {'seeds': sorted({r['seed'] for r in group}), 'n': len(group)//2, 'points': {}}
        for point in ['best','last']:
            rows = [r for r in group if r['point'] == point]
            summaries[study]['points'][point] = {endpoint: {
                'mean': {k: mean(r[endpoint+'_metrics'][k] for r in rows) for k in KEYS},
                'sample_sd': {k: stdev(r[endpoint+'_metrics'][k] for r in rows) if len(rows)>1 else None for k in KEYS}}
                for endpoint in ['raw','fixed']}
    state.update(status='COMPLETE', summaries=summaries,
                 limitations='Gated exploratory studies; a failed gate has n=1 and SD unknown, not zero. Repeats are conditional on the shared course initializer and already-used development validation. No independent hidden accuracy.')
except Exception as exc:
    state.update(status='FAILED', error=repr(exc)); raise
finally:
    save()
