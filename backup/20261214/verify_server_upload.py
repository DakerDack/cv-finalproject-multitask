"""Metadata only: no asset payload downloads, per the user's latest instruction."""
from pathlib import Path
import hashlib, json
from datetime import datetime, timezone, timedelta
from github_api import GitHub, PUBLIC

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
manifest = json.loads((B / 'backup_manifest.json').read_text(encoding='utf-8'))
assets = {a['asset_id']: a for a in manifest['assets'].values()}
for obj in manifest['objects'].values():
    storage = obj['storage']
    if storage['kind'] == 'raw':
        assets[storage['asset_id']] = storage
gh = GitHub()
assert gh.call('', anonymous=True)['private'] is False
tags = sorted({a['tag'] for a in assets.values()})
remote = {}
for tag in tags:
    release = gh.call('/releases/tags/' + tag, anonymous=True)
    assert not release['draft']
    for asset in gh.call('/releases/' + str(release['id']) + '/assets?per_page=100', anonymous=True):
        remote[asset['id']] = asset
verified = []
for asset_id, expected in assets.items():
    actual = remote[asset_id]
    assert actual['state'] == 'uploaded'
    assert actual['size'] == expected['bytes'] and actual['digest'] == 'sha256:' + expected['sha256'], expected['name']
    assert actual['name'] == expected['name']
    verified.append({'id': asset_id, 'name': actual['name'], 'bytes': actual['size'],
        'sha256': expected['sha256'], 'url': actual['browser_download_url'], 'tag': expected['tag']})
result = {'status': 'PASS_ALL_SERVER_SHA256_AND_SIZES',
    'verified_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
    'release_url': PUBLIC + '/releases/tag/complete-backup-20261214',
    'manifest_sha256': hashlib.sha256((B / 'backup_manifest.json').read_bytes()).hexdigest(),
    'file_paths': len(manifest['files']), 'objects': len(manifest['objects']),
    'verified_payload_assets': len(verified), 'assets': verified,
    'asset_payloads_downloaded_by_this_check': False,
    'verification_scope': 'GitHub-computed full-asset SHA256 and byte size, uploaded state, public release metadata',
    'full_download_recovery_checks': 'Cancelled by explicit user instruction; not claimed complete'}
(B / 'SERVER_UPLOAD_VERIFICATION.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: result[k] for k in ['status', 'file_paths', 'objects', 'verified_payload_assets']}), flush=True)
