"""Finish the already active process, cancel future jobs, close actual evidence."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'research/20261205'
PATH=BASE/'user_scope_stop_execution.json'


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


state=read(PATH)
try:
    process=psutil.Process(state['active_training_pid'])
    assert Path(process.cwd()).resolve()==ROOT
    assert 'scripts/train_research.py' in process.cmdline()
    assert state['active_run'] in ' '.join(process.cmdline())
    state['active_process_creation_time']=process.create_time();write(PATH,state)
    while True:
        try:
            exit_code=process.wait(timeout=5)
            break
        except psutil.TimeoutExpired:
            pass
    assert exit_code==0, f'Active training exited {exit_code}; preserve and inspect, do not start another'
    run=ROOT/'outputs'/state['active_run']
    with (run/'history.csv').open(encoding='utf-8-sig') as f:history=list(csv.DictReader(f))
    cfg=read(run/'config.json')
    assert [int(r['epoch']) for r in history]==list(range(1,cfg['epochs']+1))
    assert cfg['epochs']==24 and (run/'last_joint.pt').is_file() and (run/'last_evaluation.pt').is_file()
    # Both controllers were suspended; terminate only after their child finished.
    for pid,tag in [(state['suspended_driver_pid'],'scripts/run_performance_plan.py'),
                    (state['suspended_serial_manager_pid'],'research/20261205/continue_queue.py')]:
        p=psutil.Process(pid)
        assert Path(p.cwd()).resolve()==ROOT and tag in p.cmdline()
        assert not [c for c in p.children() if c.is_running()]
        p.terminate();p.wait(timeout=10)
    path=BASE/'performance_confirmation/execution.json';receipt=read(path)
    job=receipt['current_job'];assert job['run_name']==state['active_run']
    receipt['results'].append({**job,'exit_code':exit_code,'best_metrics':read(run/'best_metrics.json'),
        'last_metrics':history[-1],'checkpoint_sha256':sha(run/'best_joint.pt'),
        'total_epoch_seconds':sum(float(r['elapsed_seconds']) for r in history),
        'completion_registered_by':'close_user_scope.py after original trainer exited 0; controller deliberately suspended to prevent next job'})
    plan=read(BASE/'performance_confirmation_plan.json')
    names={r['run_name'] for r in receipt['results']}
    cancelled=[{**j,'status':'CANCELLED_BY_USER_BEFORE_START','epochs_completed':0} for j in plan['jobs'] if j['run_name'] not in names]
    assert len(receipt['results'])==3 and len(cancelled)==1
    receipt.update(status='PARTIAL_USER_CANCELLED',cancelled_jobs=cancelled,finished_unix=time.time())
    receipt.pop('current_job',None);write(path,receipt)
    serial_path=BASE/'serial_queue/execution.json';serial=read(serial_path)
    serial.update(status='CLOSED_USER_SCOPE',active_training_completed=True,no_further_training=True,
                  final_completed_run=state['active_run'],cancelled_unstarted_jobs=[j['run_name'] for j in cancelled])
    write(serial_path,serial)
    state.update(status='TRAINING_CLOSED_WAITING_INDEPENDENT_EVALUATIONS',active_exit_code=exit_code,
                 active_epochs_completed=len(history),cancelled_jobs=cancelled,
                 active_best_sha256=sha(run/'best_joint.pt'),training_closed_unix=time.time());write(PATH,state)
    expected=set()
    for group in ['loss_ablation','performance_exploration','performance_confirmation','yolo_exploration','yolo_confirmation']:
        expected.update(row['run_name'] for row in read(BASE/group/'execution.json')['results'] if row.get('exit_code')==0 and 'best_metrics' in row)
    assert len(expected)==25
    for group,point in [('confirmed_evaluations_v2','best'),('confirmed_last_evaluations_v2','last')]:
        while True:
            path=BASE/group/'execution.json';evaluation=read(path)
            assert evaluation['status']!='FAILED', f'Inspect {group}; validation-only repair is permitted'
            done={r['run_name'] for r in evaluation['results']}
            ready=done==expected and all((Path(r['raw_evaluation'])/'error_analysis.json').is_file() and
                (not r['group'].startswith('yolo') or 'fixed_inference_metrics' in r) for r in evaluation['results'])
            matches=[]
            for p in psutil.process_iter(['name','cmdline']):
                cmd=p.info['cmdline'] or []
                if (p.info['name'] or '').lower()!='python.exe' or 'research/20261205/evaluate_completed_runs.py' not in cmd:continue
                if ('--point' in cmd)==(point=='last') and Path(p.cwd()).resolve()==ROOT:matches.append(p)
            if ready and all(not p.children() for p in matches):
                for p in matches:p.terminate();p.wait(timeout=10)
                before=path.with_name('before_user_scope_close.json');before.write_bytes(path.read_bytes())
                evaluation.update(status='COMPLETE_AVAILABLE_RUNS_USER_CLOSED',validated_completed_runs=25,
                    original_planned_main_runs=26,cancelled_not_evaluated=['research_20261205_perf_rot90_s44'],
                    user_scope_closed_unix=time.time())
                write(path,evaluation);break
            time.sleep(10)
    frontier=read(BASE/'frontier_main/execution.json');assert frontier['status']=='COMPLETE'
    destination=BASE/'frontier_final';destination.mkdir(exist_ok=False)
    frontier.update(all_evaluations_reused=True,no_new_model_or_setting=True,
        user_scope='Only completed main study; optional studies cancelled before training. No new inference or optimization here.',
        source_execution_sha256=sha(BASE/'frontier_main/execution.json'))
    write(destination/'execution.json',frontier)
    state.update(status='COMPLETE_USER_SCOPE_CLOSED',validated_completed_runs=25,closed_unix=time.time(),no_further_training=True)
except Exception as exc:
    state.update(status='CLOSURE_REQUIRES_INSPECTION',error=repr(exc));raise
finally:write(PATH,state)
print(json.dumps(state,ensure_ascii=False),flush=True)
