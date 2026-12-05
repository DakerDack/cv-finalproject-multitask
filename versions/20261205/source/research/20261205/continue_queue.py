"""Finish the registered GPU budgets serially, preserving every run and failure."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'research/20261205'
OUT = BASE/'serial_queue'
OUT.mkdir(exist_ok=False)
state = {'status': 'RUNNING', 'started_unix': time.time(), 'completed': []}
plans = [BASE/'yolo_confirmation_plan.json', BASE/'performance_confirmation_plan.json']
state['plan_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in plans}


def save(stage):
    state['stage'] = stage
    state['updated_unix'] = time.time()
    (OUT/'execution.json').write_text(json.dumps(state, indent=2), encoding='utf-8')


def wait_complete(group):
    while True:
        data = json.loads((BASE/group/'execution.json').read_text(encoding='utf-8'))
        if data['status'] in ['COMPLETE', 'FAILED']:
            return data['status']
        save('waiting_'+group)
        time.sleep(45)


def run(name, command):
    save(name)
    print('START', name, flush=True)
    with (OUT/(name+'.log')).open('x', encoding='utf-8') as log:
        result = subprocess.run([sys.executable, '-u', *command], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT)
    state['completed'].append({'stage': name, 'exit_code': result.returncode, 'finished_unix': time.time()})
    assert result.returncode == 0, f'Retained failed stage {name}'
    print('COMPLETE', name, flush=True)


try:
    status = wait_complete('yolo_exploration')
    schedule = json.loads((BASE/'resource_schedule.json').read_text(encoding='utf-8'))
    if schedule['status'] == 'RESOURCE_SUSPENDED':
        run('resume_fcos', ['research/20261205/schedule_gpu.py', 'resume'])
    assert status == 'COMPLETE', 'YOLO exploration failed; FCOS resumed but dependent study requires inspection'
    assert wait_complete('loss_ablation') == 'COMPLETE'
    run('summarize_loss', ['scripts/summarize_research.py', '--execution',
        'research/20261205/loss_ablation/execution.json', '--output', 'research/20261205/loss_results'])
    for plan in plans:
        assert hashlib.sha256(plan.read_bytes()).hexdigest() == state['plan_sha256'][str(plan)]
        run(plan.stem, ['scripts/run_performance_plan.py', '--plan', str(plan)])
    state['status'] = 'COMPLETE'
except Exception as exc:
    state.update(status='FAILED', error=repr(exc))
    raise
finally:
    save(state['status'])
