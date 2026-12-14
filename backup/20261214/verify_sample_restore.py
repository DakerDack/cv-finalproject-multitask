"""Actually restore the published final packet, model and diverse original paths."""
from pathlib import Path
import hashlib, json, subprocess, sys, zipfile

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
manifest = json.loads((B / 'backup_manifest.json').read_text(encoding='utf-8'))
paths = {f['path']: f for f in manifest['files']}
selected = [
    'delivery/final_20261214_v2/第5组期末大作业_多任务计算机视觉智能分析平台.zip',
    'artifacts/final_model_20261205_v2/best_joint.pt', 'src/yolo_joint.py',
    'tests/test_delivery_paths.py',
    'outputs/research_20261205_yolojoint_loss312_s44/best_joint.pt']
selected = [p for p in selected if p in paths]
source_storage = manifest['objects'][paths['src/yolo_joint.py']['sha256']]['storage']
source_shard = source_storage['asset']
for prefix in ['data/train/', 'data/test/', 'outputs/', 'research/', 'handoff/']:
    candidate = next((f['path'] for f in manifest['files'] if f['path'].startswith(prefix)
        and manifest['objects'][f['sha256']]['storage'].get('asset') == source_shard), None)
    if candidate:
        selected.append(candidate)
selected = list(dict.fromkeys(selected))
assert len(selected) >= 7
(B / 'sample_restore_selection.json').write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding='utf-8')
command = [sys.executable, str(B / 'full_download_verification/restore_backup.py'), '--manifest',
    str(B / 'full_download_verification/.cv_backup_downloads/backup_manifest.json'),
    '--target', str(B / 'sample_restore'), '--proxy', 'http://127.0.0.1:7890', '--workers', '4']
for path in selected:
    command.extend(['--include', path])
subprocess.run(command, check=True)
for rel in selected:
    actual = hashlib.sha256((B / 'sample_restore' / rel).read_bytes()).hexdigest()
    assert actual == paths[rel]['sha256'], rel
packet_path = B / 'sample_restore' / selected[0]
with zipfile.ZipFile(packet_path) as packet:
    assert packet.testzip() is None and len(packet.namelist()) == 190
print(json.dumps({'status': 'PASS_REAL_RESTORE_DIVERSE_PATHS_AND_FINAL_PACKET_CRC',
    'files': len(selected), 'packet_members': 190}, ensure_ascii=False), flush=True)
