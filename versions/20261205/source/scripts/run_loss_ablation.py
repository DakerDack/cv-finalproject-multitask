"""Execute a preregistered, serial loss-weight experiment using the existing trainer."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    out = ROOT / plan['evidence_directory']
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / 'execution.json'
    if receipt.exists():
        raise FileExistsError('Use a new plan/evidence directory; never overwrite an experiment.')
    frozen = {str(path.relative_to(ROOT)): sha(path) for path in
              [*sorted((ROOT/'src').glob('*.py')), ROOT/'scripts/train.py',
               ROOT/plan['split_file'], ROOT/plan['initial_checkpoint']]}
    results = []
    state = {'plan_sha256': sha(args.plan), 'input_sha256': frozen, 'results': results,
             'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'RUNNING',
             'initialization_note': 'Constructor random; all tensors strictly replaced by existing joint checkpoint. Its historical ImageNet initialization is inherited, not downloaded.'}
    write(receipt, state)
    for job in plan['jobs']:
        assert all(sha(ROOT/name) == value for name, value in frozen.items()), 'Frozen input changed'
        weights = job['weights']
        cmd = [sys.executable, '-u', 'scripts/train.py', '--detector', 'fcos',
               '--run-name', job['run_name'], '--epochs', str(plan['epochs']),
               '--imgsz', str(plan['imgsz']), '--batch-size', str(plan['batch_size']),
               '--lr', str(plan['lr']), '--seed', str(job['seed']), '--workers', '0',
               '--device', 'cuda:0', '--split-file', plan['split_file'], '--augment',
               '--no-pretrained', '--init-from', plan['initial_checkpoint'],
               '--cls-weight', str(weights[0]), '--det-weight', str(weights[1]),
               '--seg-weight', str(weights[2])]
        state['current_job'] = job
        write(receipt, state)
        print('START', job['run_name'], flush=True)
        with (out/f"{job['run_name']}.log").open('x', encoding='utf-8') as log:
            log.write(json.dumps(cmd, ensure_ascii=False)+'\n'); log.flush()
            result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        record = {**job, 'exit_code': result.returncode}
        if result.returncode:
            results.append(record); state['status'] = 'FAILED'; write(receipt, state)
            raise RuntimeError(f"Training failed: {job['run_name']}; inspect its retained log")
        run = ROOT/'outputs'/job['run_name']
        with (run/'history.csv').open(encoding='utf-8-sig') as f:
            history = list(csv.DictReader(f))
        assert [int(row['epoch']) for row in history] == list(range(1, plan['epochs']+1))
        record.update(best_metrics=json.loads((run/'best_metrics.json').read_text(encoding='utf-8')),
                      last_metrics=history[-1], checkpoint_sha256=sha(run/'best_joint.pt'),
                      total_epoch_seconds=sum(float(row['elapsed_seconds']) for row in history))
        results.append(record)
        write(receipt, state)
        print('FINISHED', job['run_name'], json.dumps({k: record['best_metrics'][k] for k in
              ['classification_map', 'detection_map50', 'segmentation_miou']}), flush=True)
    state['status'] = 'COMPLETE'
    state['finished_utc'] = datetime.now(timezone.utc).isoformat()
    state.pop('current_job', None)
    write(receipt, state)


if __name__ == '__main__':
    main()
