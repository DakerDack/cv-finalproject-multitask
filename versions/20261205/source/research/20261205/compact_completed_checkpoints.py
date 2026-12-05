"""Transparent lossless Windows compression of completed NEW research PT files."""
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'research/20261205'
OUT = BASE/'checkpoint_storage_compression'
OUT.mkdir(exist_ok=False)
get_size = ctypes.windll.kernel32.GetCompressedFileSizeW
get_size.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
get_size.restype = ctypes.c_ulong
names = []
for group in ['loss_ablation','performance_exploration','performance_confirmation','yolo_exploration','yolo_confirmation']:
    path = BASE/group/'execution.json'
    if path.exists():
        receipt = json.loads(path.read_text(encoding='utf-8'))
        names.extend(r['run_name'] for r in receipt['results'] if r.get('exit_code') == 0 and 'best_metrics' in r)
state = {'status': 'RUNNING', 'completed_runs_only': sorted(names), 'files': 0, 'reported_bytes_saved': 0,
         'free_bytes_before': shutil.disk_usage(ROOT).free,
         'scope': 'Only our new completed research checkpoints. Teacher/data/old outputs/active run excluded. Paths, logical contents and SHA unchanged.'}
try:
    for name in names:
        assert name.startswith('research_20261205_')
        folder = (ROOT/'outputs'/name).resolve()
        assert folder.is_relative_to((ROOT/'outputs').resolve())
        for path in sorted(folder.rglob('*.pt')):
            assert path.resolve().is_relative_to(folder)
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            allocation_before = int(get_size(str(path), None))
            result = subprocess.run(['compact.exe','/C','/EXE:LZX','/I','/Q',str(path)],
                                    capture_output=True,encoding='gbk',errors='replace')
            after = hashlib.sha256(path.read_bytes()).hexdigest()
            allocation_after = int(get_size(str(path), None))
            row = {'path': str(path), 'sha256_before': before, 'sha256_after': after,
                   'logical_bytes':path.stat().st_size, 'reported_bytes_before':allocation_before,
                   'reported_bytes_after':allocation_after,'compact_exit':result.returncode}
            with (OUT/'files.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(row)+'\n')
            assert before == after and result.returncode == 0, 'Inspect retained compression record'
            state['files'] += 1
            state['reported_bytes_saved'] += allocation_before-allocation_after
            (OUT/'execution.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
        print('CONTENT_HASHES_UNCHANGED',name,flush=True)
    state.update(status='COMPLETE_LOGICAL_CONTENT_UNCHANGED',free_bytes_after=shutil.disk_usage(ROOT).free)
except Exception as exc:
    state.update(status='FAILED',error=repr(exc));raise
finally:
    (OUT/'execution.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
print(json.dumps(state),flush=True)
