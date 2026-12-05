"""Read-only compact status of the active registered training pipelines."""
import csv
import json
from pathlib import Path

rows = []
schedule_path = Path('research/20261205/resource_schedule.json')
schedule = json.loads(schedule_path.read_text(encoding='utf-8')) if schedule_path.exists() else {}
for group in ['loss_ablation', 'performance_exploration', 'yolo_exploration', 'performance_confirmation', 'yolo_confirmation']:
    path = Path('research/20261205')/group/'execution.json'
    if not path.exists():
        continue
    state = json.loads(path.read_text(encoding='utf-8'))
    job = state.get('current_job', {})
    history = Path('outputs')/job.get('run_name', '')/'history.csv'
    epochs = list(csv.DictReader(history.open(encoding='utf-8-sig'))) if history.is_file() else []
    status = 'RESOURCE_SUSPENDED' if schedule.get('status') == 'RESOURCE_SUSPENDED' and schedule.get('run') == job.get('run_name') else state['status']
    rows.append({'group': group, 'status': status, 'completed': len(state['results']),
                 'run': job.get('run_name'), 'last': epochs[-1] if epochs else None})
print(json.dumps(rows, ensure_ascii=False))
