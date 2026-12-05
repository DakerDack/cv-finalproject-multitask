"""Complete native evaluation of a finite stored shared-model Pareto candidate set."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import torch

KEYS = ['classification_map', 'detection_map50', 'segmentation_miou']


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--execution', type=Path, nargs='+', required=True)
    p.add_argument('--reuse-evaluation', type=Path, nargs='*', default=[])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    points = []; best_keys = set()
    base = json.loads(Path('artifacts/evaluation_final/metrics.json').read_text(encoding='utf-8'))
    for path in args.execution:
        receipt = json.loads(path.read_text(encoding='utf-8')); assert receipt['status'] == 'COMPLETE'
        for run in receipt['results']:
            assert run['exit_code'] == 0
            folder = Path('outputs')/run['run_name']
            rows = [json.loads(line) for line in (folder/'metrics_by_epoch.jsonl').read_text(encoding='utf-8').splitlines()]
            assert [r['epoch'] for r in rows] == list(range(1, run['epochs']+1))
            chosen = max(rows, key=lambda r: sum(r[k] for k in KEYS))
            best_keys.add((run['run_name'], chosen['epoch']))
            for row in rows:
                if all(row[k] >= base[k] for k in KEYS):
                    points.append({'run_name': run['run_name'], 'epoch': row['epoch'], **{k: row[k] for k in KEYS}})
    chosen = []
    for row in points:
        dominated = any(all(other[k] >= row[k] for k in KEYS[1:]) and
                        any(other[k] > row[k] for k in KEYS[1:]) for other in points)
        forced = ((row['run_name'], row['epoch']) in best_keys or
                  (row['run_name'] == 'research_20261205_yolojoint_loss312_s42' and row['epoch'] == 37))
        if not dominated or forced:
            folder = Path('outputs')/row['run_name']
            source = folder/'checkpoints'/f"epoch_{row['epoch']:03d}.pt"
            if not source.is_file() and (row['run_name'], row['epoch']) in best_keys:
                source = folder/'best_joint.pt'
            if not source.is_file():
                row['status'] = 'NOT_SAVED_NOT_EVALUATED'
            else:
                row.update(source=str(source), status='PENDING')
            chosen.append(row)
    state = {'status': 'RUNNING', 'candidate_definition': 'Raw detection/segmentation global frontier + original per-run mean-best + incumbent37; all raw tasks at least old complete FCOS baseline.',
             'started_unix': time.time(), 'candidates': chosen,
             'inference': {'imgsz': 640, 'classification_detection_logit_mix_beta': .75,
                           'detection_image_prior_alpha': 0., 'segmentation_background_bias': 1.,
                           'segmentation_image_prior_gamma': 1., 'classification_temperature': 1.}}
    cached = [(path, json.loads((path/'metrics.json').read_text(encoding='utf-8'))) for path in args.reuse_evaluation]
    write(args.output/'execution.json', state)
    for row in chosen:
        if row['status'] != 'PENDING': continue
        name = row['run_name']+f"_epoch{row['epoch']:03d}"
        folder = args.output/name; folder.mkdir()
        cp = torch.load(row['source'], map_location='cpu', weights_only=False)
        assert cp['config']['model_type'] == 'yolo_joint' and cp['best_epoch'] == row['epoch']
        source_sha = hashlib.sha256(Path(row['source']).read_bytes()).hexdigest()
        reused = False
        for directory, metrics in cached:
            if metrics['config']['run_name'] != row['run_name'] or metrics['checkpoint_epoch'] != row['epoch']:
                continue
            if not all(float(metrics['config'].get(k, 1. if k == 'classification_temperature' else 0.)) == value
                       for k, value in state['inference'].items()):
                continue
            old = Path(metrics['checkpoint'])
            assert hashlib.sha256(old.read_bytes()).hexdigest() == metrics['checkpoint_sha256']
            stored = torch.load(old, map_location='cpu', weights_only=False)
            assert stored['model'].keys() == cp['model'].keys()
            assert all(torch.equal(v, stored['model'][k]) for k, v in cp['model'].items())
            assert stored['config']['yolo_architecture'] == cp['config']['yolo_architecture']
            assert metrics['validation_images'] == metrics['backbone_forward_calls'] == 117
            row.update(status='COMPLETE', source_sha256=source_sha, checkpoint=str(old),
                       checkpoint_sha256=metrics['checkpoint_sha256'], model_tensors_changed=0,
                       evaluation=str(directory), fixed_metrics={k: metrics[k] for k in KEYS},
                       evaluation_reused_after_exact_model_and_config_check=True)
            del stored; reused = True; break
        if reused:
            del cp; write(args.output/'execution.json', state)
            print('REUSED_EXACT_EVALUATION', name, flush=True); continue
        derived = {'model': cp['model'], 'epoch': row['epoch'], 'config': {**cp['config'], **state['inference']},
                   'inference_derivation': {'source_sha256': source_sha, 'changed_model_tensors': 0}}
        target = folder/'fixed_inference.pt'; torch.save(derived, target)
        reload = torch.load(target, map_location='cpu', weights_only=False)
        assert cp['model'].keys() == reload['model'].keys()
        assert all(torch.equal(v, reload['model'][k]) for k, v in cp['model'].items())
        del cp, derived, reload
        command = [sys.executable, '-u', 'scripts/evaluate_yolo_joint.py', '--checkpoint', str(target),
                   '--output', str(folder/'evaluation'), '--device', 'cpu', '--batch-size', '1']
        row['status'] = 'RUNNING'; write(args.output/'execution.json', state)
        with (folder/'evaluation.log').open('x', encoding='utf-8') as log:
            log.write(json.dumps(command)+'\n'); log.flush()
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            row.update(status='FAILED', exit_code=result.returncode); state['status'] = 'FAILED'
            write(args.output/'execution.json', state); raise RuntimeError('Retained failed frontier evaluation')
        metrics = json.loads((folder/'evaluation/metrics.json').read_text(encoding='utf-8'))
        assert metrics['validation_images'] == metrics['backbone_forward_calls'] == 117
        row.update(status='COMPLETE', source_sha256=source_sha,
                   checkpoint=str(target), checkpoint_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                   model_tensors_changed=0, evaluation=str(folder/'evaluation'),
                   fixed_metrics={k: metrics[k] for k in KEYS})
        assert hashlib.sha256(Path(row['source']).read_bytes()).hexdigest() == source_sha
        write(args.output/'execution.json', state)
        print('FRONTIER_VALIDATED', name, row['fixed_metrics'], flush=True)
    state.update(status='COMPLETE', finished_unix=time.time())
    write(args.output/'execution.json', state)


if __name__ == '__main__': main()
