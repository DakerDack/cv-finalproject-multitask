"""Suspend/resume only our named FCOS job to avoid concurrent GPU contention."""
import argparse
import json
from pathlib import Path
import time
import psutil

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT/'research/20261205/resource_schedule.json'

p = argparse.ArgumentParser()
p.add_argument('action', choices=['suspend', 'resume'])
p.add_argument('--run')
args = p.parse_args()
if args.action == 'suspend':
    assert args.run and args.run.startswith('research_20261205_loss')
    assert not RECORD.exists(), 'Keep the original scheduling record'
    matches = []
    for proc in psutil.process_iter(['cmdline', 'cwd'], ad_value=None):
        command, cwd = proc.info['cmdline'], proc.info['cwd']
        if (command and cwd and len(command) > 2 and command[1:3] == ['-u', 'scripts/train.py']
                and args.run in command and Path(cwd).resolve() == ROOT):
            matches.append(proc)
    assert len(matches) == 1, 'Only one exact owned run may be suspended'
    proc = matches[0]
    state = {'status': 'SUSPEND_REQUESTED', 'run': args.run, 'pid': proc.pid,
             'create_time': proc.create_time(), 'command': proc.cmdline(), 'cwd': str(ROOT),
             'suspended_unix': time.time(),
             'resume_after': 'yolo_exploration/execution.json COMPLETE or FAILED',
             'reason': 'FCOS epoch increased to148.9s with GPU7733/8188MiB under concurrent training. Config, RNG, state and full budget preserved; paused epoch timing is not a fair benchmark.'}
    RECORD.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    proc.suspend()
    state['status'] = 'RESOURCE_SUSPENDED'
else:
    state = json.loads(RECORD.read_text(encoding='utf-8'))
    assert state['status'] == 'RESOURCE_SUSPENDED'
    proc = psutil.Process(state['pid'])
    assert proc.create_time() == state['create_time'] and proc.cmdline() == state['command'], 'PID identity changed'
    proc.resume()
    state.update(status='RESUMED', resumed_unix=time.time())
RECORD.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(state, ensure_ascii=False, indent=2))
