"""Merge the completed main study with positively gated repeated studies."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'research/20261205'
OUT = BASE/'final_frontier_queue'
OUT.mkdir(exist_ok=False)
state = {'status': 'WAITING_OPTIONAL_AND_MAIN_FRONTIER', 'started_unix': time.time()}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save():
    state['updated_unix'] = time.time()
    (OUT/'execution.json').write_text(json.dumps(state, indent=2), encoding='utf-8')


try:
    save()
    while True:
        optional = read(BASE/'optional_evaluations/execution.json')
        main_path = BASE/'frontier_main/execution.json'
        main = read(main_path) if main_path.exists() else {'status': 'NOT_STARTED'}
        assert optional['status'] != 'FAILED' and main['status'] != 'FAILED'
        if optional['status'] == main['status'] == 'COMPLETE':
            break
        time.sleep(45)
    receipts = [BASE/('yolo_'+phase)/'execution.json' for phase in ['exploration','confirmation']]
    excluded = []
    for study, gate_name in [('photometric','photometric_gate_v2'),('segmentation_balance','segmentation_balance_gate')]:
        gate = read(BASE/gate_name/'execution.json')
        if gate['continuation_gate_passed']:
            assert gate['status'] == 'COMPLETE_REPEATED'
            receipts.extend(BASE/(study+'_'+phase)/'execution.json' for phase in ['exploration','confirmation'])
        else:
            excluded.append({'study':study,'reason':'Predeclared full-model gate failed; n=1 retained as negative, no alternative epoch used to rescue method.'})
    reused = {row['evaluation'] for row in main['candidates'] if row['status']=='COMPLETE'}
    reused.update(row['fixed_evaluation'] for row in optional['results'])
    command = [sys.executable,'-u','scripts/evaluate_yolo_frontier.py','--execution',*map(str,receipts),
               '--reuse-evaluation',*sorted(reused),'--output',str(BASE/'frontier_final')]
    state.update(status='RUNNING', command=command, negative_studies_excluded_from_adoption=excluded); save()
    with (OUT/'evaluation.log').open('x',encoding='utf-8') as log:
        log.write(json.dumps(command)+'\n');log.flush()
        result = subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    assert result.returncode==0,'Retained final frontier failure'
    assert read(BASE/'frontier_final/execution.json')['status']=='COMPLETE'
    state['status']='COMPLETE'
except Exception as exc:
    state.update(status='FAILED',error=repr(exc));raise
finally:
    save()
