"""Run the registered rotation/EMA candidates serially and retain all failures."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    trainer = plan.get('trainer', 'scripts/train_research.py')
    out = Path(plan['evidence_directory']); out.mkdir(parents=True, exist_ok=False)
    state = {'status': 'RUNNING', 'started_utc': datetime.now(timezone.utc).isoformat(),
             'plan_sha256': hashlib.sha256(args.plan.read_bytes()).hexdigest(), 'results': []}
    inputs = [*Path('src').glob('*.py'), Path('scripts/train.py'), Path('scripts/train_research.py'),
              Path('scripts/train_yolo_joint.py'),
              Path(trainer), Path('artifacts/split_manifest.json'),
              *{Path(job.get('init_from') or job['init_detector']) for job in plan['jobs']},
              *{Path(job['source_split']) for job in plan['jobs'] if 'source_split' in job}]
    state['input_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    for job in plan['jobs']:
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in state['input_sha256'].items())
        config = out/f"{job['run_name']}.json"; write(config, job)
        state['current_job'] = job; write(out/'execution.json', state)
        cmd = [sys.executable, '-u', trainer, '--config', str(config)]
        print('START', job['run_name'], flush=True)
        with (out/f"{job['run_name']}.log").open('x', encoding='utf-8') as log:
            log.write(json.dumps(cmd)+'\n'); log.flush()
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        record = {**job, 'exit_code': result.returncode}
        state['results'].append(record)
        if result.returncode:
            state['status'] = 'FAILED'; write(out/'execution.json', state)
            raise RuntimeError(f"Failed retained run: {job['run_name']}")
        run = Path('outputs')/job['run_name']
        with (run/'history.csv').open(encoding='utf-8-sig') as f:
            history = list(csv.DictReader(f))
        assert [int(row['epoch']) for row in history] == list(range(1, job['epochs']+1))
        record.update(best_metrics=json.loads((run/'best_metrics.json').read_text(encoding='utf-8')),
                      last_metrics=history[-1], checkpoint_sha256=hashlib.sha256((run/'best_joint.pt').read_bytes()).hexdigest(),
                      total_epoch_seconds=sum(float(row['elapsed_seconds']) for row in history))
        write(out/'execution.json', state)
        print('FINISHED', job['run_name'], {k: record['best_metrics'][k] for k in
              ['classification_map', 'detection_map50', 'segmentation_miou']}, flush=True)
    state['status'] = 'COMPLETE'; state.pop('current_job', None)
    state['finished_utc'] = datetime.now(timezone.utc).isoformat(); write(out/'execution.json', state)


if __name__ == '__main__':
    main()
