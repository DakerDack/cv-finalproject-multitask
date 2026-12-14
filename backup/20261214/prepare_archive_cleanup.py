"""Read-only pre-delete gate: require complete anonymous payload verification."""
from pathlib import Path
import hashlib, json, os

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
manifest = json.loads((B / 'backup_manifest.json').read_text(encoding='utf-8'))
verification = json.loads((B / 'full_download_verification/RESTORE_VERIFICATION.json').read_text(encoding='utf-8'))
assert verification['status'] == 'PASS_ANONYMOUS_FULL_PAYLOAD_VERIFICATION'
assert verification['selected_files'] == len(manifest['files'])
assert verification['verified_objects'] == len(manifest['objects'])
assert verification['manifest_sha256'] == hashlib.sha256((B / 'backup_manifest.json').read_bytes()).hexdigest()
restored = json.loads((B / 'sample_restore/RESTORE_VERIFICATION.json').read_text(encoding='utf-8'))
assert restored['status'] == 'PASS_ANONYMOUS_RESTORE' and restored['restored_files'] > 0

directories = [
    'handoff', 'research', 'delivery/conference_20261210', 'delivery/documents',
    'delivery/final_20261214', 'delivery/packages', 'delivery/platform',
    'delivery/predictions', 'delivery/qa', 'delivery/research_20261205',
    'delivery/supplement_20261209', 'delivery/final_20261214_v2/reproduction',
    'delivery/final_20261214_v2/source_stage', 'delivery/final_20261214_v2/report_render']
members = {f['path']: f for f in manifest['files']}
targets, total, count = [], 0, 0

def verify(path):
    global total, count
    path = path.resolve()
    assert path.is_relative_to(ROOT.resolve()) and not path.is_symlink(), str(path)
    st = path.stat(follow_symlinks=False)
    assert not getattr(st, 'st_file_attributes', 0) & 0x400, str(path)
    rel = path.relative_to(ROOT).as_posix()
    if '__pycache__' not in path.parts and not rel.endswith(('.pyc', '.pyo')):
        item = members[rel]  # An unknown new file blocks deletion.
        assert st.st_size == item['bytes'], rel
        h = hashlib.sha256()
        with path.open('rb') as f:
            while chunk := f.read(8 * 1024**2):
                h.update(chunk)
        assert h.hexdigest() == item['sha256'], 'Changed after backup: ' + rel
    total += st.st_size
    count += 1

for rel in directories:
    directory = ROOT / rel
    if not directory.exists():
        continue
    for parent, dirs, names in os.walk(directory, followlinks=False, onerror=lambda error: (_ for _ in ()).throw(error)):
        for name in dirs:
            st = (Path(parent) / name).stat(follow_symlinks=False)
            assert not getattr(st, 'st_file_attributes', 0) & 0x400
        for name in names:
            verify(Path(parent) / name)
    targets.append({'path': str(directory.resolve()), 'recursive': True})
for item in manifest['files']:
    rel = item['path']
    if rel.startswith('outputs/') and rel.endswith(('.pt', '.pth')):
        path = ROOT / rel
        verify(path)
        targets.append({'path': str(path.resolve()), 'recursive': False})
result = {'status': 'PASS_COMPLETE_REMOTE_BACKUP_AND_UNCHANGED_LOCAL_SOURCES',
    'targets': targets, 'files': count, 'bytes': total,
    'manifest_sha256': verification['manifest_sha256']}
(B / 'archive_cleanup_plan.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: result[k] for k in ['status', 'files', 'bytes']}), flush=True)
