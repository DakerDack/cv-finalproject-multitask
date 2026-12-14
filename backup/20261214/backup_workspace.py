"""Content-addressed full project backup. No deletion of project source files."""
from pathlib import Path
from collections import defaultdict
import argparse, hashlib, json, os, re, time, zipfile, urllib.parse, urllib.error
import socket, http.client
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from github_api import GitHub, API, PUBLIC, OPENER

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
TAG = 'complete-backup-20261214'
SHARD_LIMIT = 480 * 1024**2
EXCLUDED_DIRS = {'delivery/cloud_backup_20261214'}
SECRET = re.compile(rb'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)')

def save(name, value):
    target = B / name
    temp = target.with_suffix(target.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(target)

def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(8 * 1024**2):
            result.update(chunk)
    return result.hexdigest()

def excluded(rel):
    return any(rel == prefix or rel.startswith(prefix + '/') for prefix in EXCLUDED_DIRS) or '__pycache__' in rel.split('/') or rel.endswith(('.pyc', '.pyo'))

def plan():
    gh = GitHub()
    assert gh.call('')['private'] is False
    assets = gh.assets()
    remote = {a['digest'].removeprefix('sha256:'): a for a in assets if a.get('digest') and not a['draft']}
    files, objects, skipped, suspicious = [], {}, [], []
    print('Hashing remaining project files...', flush=True)
    last = time.monotonic()
    for directory, dirs, names in os.walk(ROOT, followlinks=False, onerror=lambda error: (_ for _ in ()).throw(error)):
        rel_dir = Path(directory).relative_to(ROOT).as_posix()
        dirs[:] = sorted(d for d in dirs if not excluded((rel_dir + '/' + d).removeprefix('./')))
        for name in sorted(names):
            path = Path(directory) / name
            rel = path.relative_to(ROOT).as_posix()
            if excluded(rel):
                skipped.append(rel)
                continue
            st = path.stat(follow_symlinks=False)
            assert not path.is_symlink() and not getattr(st, 'st_file_attributes', 0) & 0x400, rel
            if st.st_size < 4 * 1024**2 and (path.suffix.lower() in {'.py', '.json', '.md', '.txt', '.ini', '.cfg', '.toml', '.yml', '.yaml', '.ps1', '.sh'} or name == 'config'):
                if SECRET.search(path.read_bytes()):
                    suspicious.append(rel)
            sha = digest(path)
            after = path.stat()
            assert st.st_size == after.st_size and st.st_mtime_ns == after.st_mtime_ns, 'File changed: ' + rel
            files.append({'path': rel, 'bytes': st.st_size, 'sha256': sha, 'mtime_ns': st.st_mtime_ns})
            if sha not in objects:
                obj = objects[sha] = {'bytes': st.st_size, 'source': rel}
                if sha in remote:
                    asset = remote[sha]
                    assert asset['size'] == st.st_size
                    obj['storage'] = {'kind': 'raw', 'asset_id': asset['id'], 'name': asset['name'],
                        'tag': asset['release_tag'], 'url': asset['browser_download_url'],
                        'bytes': asset['size'], 'sha256': sha}
            if time.monotonic() - last > 15:
                print(f'Hashed {len(files)} paths; {sum(o["bytes"] for o in objects.values()) / 1024**3:.2f} GiB unique', flush=True)
                last = time.monotonic()
    save('secret_scan.json', {'status': 'PASS' if not suspicious else 'BLOCKED', 'suspicious_paths': suspicious})
    assert not suspicious, 'Possible credentials detected; inspect listed paths before uploading.'
    assert all(not f['path'].startswith('delivery/cloud_backup_20261214/') for f in files)
    shards, current, size = [], [], 0
    for sha, obj in sorted(objects.items()):
        if 'storage' in obj:
            continue
        if current and size + obj['bytes'] > SHARD_LIMIT:
            shards.append(current)
            current, size = [], 0
        current.append(sha)
        size += obj['bytes']
    if current:
        shards.append(current)
    result = {'schema': 1, 'snapshot': '2026-12-14', 'original_root': str(ROOT),
        'files': files, 'objects': objects, 'shards': shards,
        'excluded': {'directories': sorted(EXCLUDED_DIRS), 'bytecode_paths': skipped,
            'previously_removed': 'disposable_cleanup_receipt.json'},
        'logical_bytes': sum(f['bytes'] for f in files), 'unique_bytes': sum(o['bytes'] for o in objects.values()),
        'new_upload_uncompressed_bytes': sum(o['bytes'] for o in objects.values() if 'storage' not in o)}
    save('backup_plan.json', result)
    print(json.dumps({k: result[k] for k in ['logical_bytes', 'unique_bytes', 'new_upload_uncompressed_bytes']}) + f' files={len(files)} shards={len(shards)}', flush=True)

def get_release(gh):
    if (B / 'release_draft.json').exists():
        saved = json.loads((B / 'release_draft.json').read_text(encoding='utf-8'))
        return gh.call('/releases/' + str(saved['id']))
    try:
        release = gh.call('/releases/tags/' + TAG)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        release = gh.call('/releases', {'tag_name': TAG, 'name': '第5组最终交付与完整可恢复项目备份 2026-12-14',
            'target_commitish': gh.call('/git/ref/heads/main')['object']['sha'], 'draft': True}, 'POST')
    return release

def upload_asset(gh, release, path, name=None):
    name = name or path.name
    sha = digest(path)
    existing = gh.call('/releases/' + str(release['id']) + '/assets?per_page=100')
    asset = next((a for a in existing if a['name'] == name), None)
    for attempt in range(5):
        if asset and asset['state'] == 'uploaded':
            break
        if asset:
            assert release['tag_name'] == TAG and asset['state'] == 'starter' and asset.get('digest') is None
            assert asset['size'] in (0, path.stat().st_size), 'Unexpected incomplete asset size; preserve it for inspection'
            gh.call('/releases/assets/' + str(asset['id']), method='DELETE')
        try:
            print(f'Uploading {name}: {path.stat().st_size / 1024**2:.1f} MiB (attempt {attempt + 1})', flush=True)
            with path.open('rb') as stream:
                asset = gh.call(release['upload_url'].split('{')[0] + '?name=' + urllib.parse.quote(name),
                    stream, 'POST', {'Content-Type': 'application/octet-stream', 'Content-Length': str(path.stat().st_size)})
            break
        except (urllib.error.URLError, TimeoutError, socket.timeout, http.client.HTTPException) as error:
            if attempt == 4:
                raise
            print('Upload connection interrupted; checking existing server asset before retry', flush=True)
            time.sleep(3)
            assets = gh.call('/releases/' + str(release['id']) + '/assets?per_page=100')
            asset = next((a for a in assets if a['name'] == name), None)
    assert asset['state'] == 'uploaded' and asset['size'] == path.stat().st_size and asset['digest'] == 'sha256:' + sha, name
    return {'kind': 'raw', 'asset_id': asset['id'], 'name': name, 'tag': TAG,
        'url': PUBLIC + '/releases/download/' + TAG + '/' + urllib.parse.quote(name),
        'bytes': asset['size'], 'sha256': sha}

def core(gh, release, plan):
    directory = ROOT / 'delivery/final_20261214_v2'
    final = directory / '第5组期末大作业_多任务计算机视觉智能分析平台'
    paths = {
        'CV_FinalDelivery_group05_20261214.zip': directory / (final.name + '.zip'),
        'report_group05_20261214.docx': final / '第5组项目设计报告.docx',
        'report_group05_20261214.pdf': final / '第5组项目设计报告.pdf',
        'source_group05_20261214.zip': final / '源码.zip',
        'FINAL_REPRODUCTION_AUDIT.json': directory / 'FINAL_REPRODUCTION_AUDIT.json'}
    result = {}
    for name, path in paths.items():
        storage = upload_asset(gh, release, path, name)
        result[name] = storage
        obj = plan['objects'].get(storage['sha256'])
        if obj:
            obj['storage'] = storage
    save('core_assets.json', result)
    save('backup_plan.json', plan)

def upload():
    plan = json.loads((B / 'backup_plan.json').read_text(encoding='utf-8'))
    gh = GitHub()
    release = get_release(gh)
    save('release_draft.json', {k: release[k] for k in ['id', 'tag_name', 'draft', 'upload_url']})
    core(gh, release, plan)
    receipts = json.loads((B / 'shard_uploads.json').read_text(encoding='utf-8')) if (B / 'shard_uploads.json').exists() else {}
    lock = threading.Lock()
    for name, entry in receipts.items():
        for sha in entry['objects']:
            plan['objects'][sha]['storage'] = {'kind': 'zip', 'asset': name, 'member': 'objects/' + sha}
    def one_shard(index, hashes):
        name = f'project_objects_{index:03d}.zip'
        if name in receipts:
            return
        archive = B / name
        if not archive.exists():
            with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
                for sha in hashes:
                    obj = plan['objects'][sha]
                    if obj.get('storage', {}).get('kind') == 'raw':
                        continue
                    path = ROOT / obj['source']
                    assert path.stat().st_size == obj['bytes'] and digest(path) == sha, obj['source']
                    z.write(path, 'objects/' + sha)
            with zipfile.ZipFile(archive) as z:
                assert z.testzip() is None
        storage = upload_asset(gh, release, archive)
        with lock:
            receipts[name] = {**storage, 'objects': [sha for sha in hashes if not plan['objects'][sha].get('storage')]}
            for sha in receipts[name]['objects']:
                plan['objects'][sha]['storage'] = {'kind': 'zip', 'asset': name, 'member': 'objects/' + sha}
            save('shard_uploads.json', receipts)
            save('backup_plan.json', plan)
        archive.unlink()  # Generated staging archive only; all original source files remain.
        print(f'Uploaded shard {index}; completed {len(receipts)}/{len(plan["shards"])}; original files retained', flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(one_shard, index, hashes) for index, hashes in enumerate(plan['shards'], 1)]
        for future in as_completed(futures):
            future.result()
    assert all('storage' in obj for obj in plan['objects'].values())
    manifest = {k: v for k, v in plan.items() if k != 'shards'}
    manifest['assets'] = {name: {k: v for k, v in receipt.items() if k != 'objects'} for name, receipt in receipts.items()}
    manifest['release_url'] = PUBLIC + '/releases/tag/' + TAG
    save('backup_manifest.json', manifest)
    for name in ['backup_manifest.json', 'restore_backup.py', 'RECOVERY.md', 'disposable_cleanup_receipt.json']:
        upload_asset(gh, release, B / name)
    print('ALL_ASSETS_UPLOADED; release remains draft pending publication and anonymous restore verification', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['plan', 'upload'])
    args = parser.parse_args()
    {'plan': plan, 'upload': upload}[args.command]()
