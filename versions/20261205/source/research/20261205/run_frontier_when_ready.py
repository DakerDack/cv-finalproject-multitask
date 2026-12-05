"""Wait for the six main runs, then inspect the stored frontier without GPU use."""
import json
from pathlib import Path
import subprocess
import sys
import time

BASE = Path('research/20261205')
OUT = BASE/'frontier_queue'
OUT.mkdir(exist_ok=False)
state = {'status': 'WAITING_MAIN_YOLO', 'started_unix': time.time()}
def save():
    state['updated_unix'] = time.time()
    (OUT/'execution.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
try:
    save()
    while True:
        gpu = json.loads((BASE/'yolo_confirmation/execution.json').read_text(encoding='utf-8'))
        fusion = json.loads((BASE/'fusion_evaluations/execution.json').read_text(encoding='utf-8'))
        assert gpu['status'] != 'FAILED' and fusion['status'] != 'FAILED'
        if gpu['status'] == fusion['status'] == 'COMPLETE': break
        time.sleep(45)
    command = [sys.executable, '-u', 'scripts/evaluate_yolo_frontier.py', '--execution',
               str(BASE/'yolo_exploration/execution.json'), str(BASE/'yolo_confirmation/execution.json'),
               '--output', str(BASE/'frontier_main'), '--reuse-evaluation',
               *[r['evaluation'] for r in fusion['results']], str(BASE/'pareto37_fixed_candidate/evaluation')]
    state['status'] = 'RUNNING_CPU_FRONTIER'; save()
    with (OUT/'frontier.log').open('x', encoding='utf-8') as log:
        log.write(json.dumps(command)+'\n'); log.flush()
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    assert result.returncode == 0
    state['status'] = 'COMPLETE'
except Exception as exc:
    state.update(status='FAILED', error=repr(exc)); raise
finally:
    save()
