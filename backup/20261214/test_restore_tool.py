"""Local regression fixture; not GitHub download evidence or model evaluation."""
from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import contextlib, hashlib, json, sys, threading, urllib.parse, urllib.request
import restore_backup

B = Path(__file__).resolve().parent
ROOT = B.parents[1]

class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

server = ThreadingHTTPServer(('127.0.0.1', 0), partial(QuietHandler, directory=str(ROOT)))
threading.Thread(target=server.serve_forever, daemon=True).start()
files, objects = [], {}
for index, rel in enumerate(['app.py', 'requirements.txt', 'README.md', '实测检查结果.md']):
    path = ROOT / rel
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    files.append({'path': rel, 'sha256': sha, 'bytes': len(data), 'mtime_ns': path.stat().st_mtime_ns})
    objects[sha] = {'bytes': len(data), 'source': rel, 'storage': {'kind': 'raw', 'asset_id': index,
        'name': 'fixture_' + str(index), 'url': 'http://127.0.0.1:' + str(server.server_port) + '/' + urllib.parse.quote(rel),
        'sha256': sha, 'bytes': len(data)}}
manifest = {'description': 'LOCAL_REGRESSION_FIXTURE_NOT_GITHUB_EVIDENCE', 'files': files, 'objects': objects, 'assets': {}}
path = B / 'local_fixture_manifest.json'
path.write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
restore_backup.OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
sys.argv = ['restore_backup.py', '--manifest', str(path), '--target', str(B / 'local_fixture_restored'), '--workers', '4']
try:
    restore_backup.main()
    for f in files:
        assert hashlib.sha256((B / 'local_fixture_restored' / f['path']).read_bytes()).hexdigest() == f['sha256']
    rejected = 0
    for bad in ['../escape', '/absolute', 'C:/escape', 'x/../../escape', '..\\escape']:
        try:
            restore_backup.safe_target(B / 'local_fixture_restored', bad)
        except RuntimeError:
            rejected += 1
    assert rejected == 5
    result = {'status': 'PASS_LOCAL_PARALLEL_RESTORE_AND_PATH_SAFETY', 'fixture_files': len(files),
        'workers': 4, 'blocked_path_traversals': rejected, 'not_remote_backup_evidence': True}
    (B / 'local_regression.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)
finally:
    server.shutdown()
    server.server_close()
