"""Fetch the exact publicly released standalone tool before running it."""
from pathlib import Path
import hashlib, json, urllib.request, time

B = Path(__file__).resolve().parent
target = B / 'full_download_verification/restore_backup.py'
target.parent.mkdir(parents=True, exist_ok=True)
url = 'https://github.com/DakerDack/cv-finalproject-multitask/releases/download/complete-backup-20261214/restore_backup.py'
opener = urllib.request.build_opener(urllib.request.ProxyHandler({'http': 'http://127.0.0.1:7890', 'https': 'http://127.0.0.1:7890'}))
with opener.open(urllib.request.Request(url + '?readback=' + str(time.time_ns()), headers={'User-Agent': 'CV-public-tool-readback'}), timeout=60) as r:
    data = r.read()
expected = hashlib.sha256((B / 'restore_backup.py').read_bytes()).hexdigest()
assert hashlib.sha256(data).hexdigest() == expected
target.write_bytes(data)
(B / 'restore_tool_public_readback.json').write_text(json.dumps({'status': 'PASS_ANONYMOUS_EXACT_TOOL_READBACK',
    'url': url, 'sha256': expected, 'bytes': len(data)}, indent=2), encoding='utf-8')
print('PASS_ANONYMOUS_EXACT_TOOL_READBACK', flush=True)
