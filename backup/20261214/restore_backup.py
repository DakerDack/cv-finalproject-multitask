"""Restore/verify the public project backup using Python's standard library."""
from pathlib import Path, PurePosixPath
from collections import defaultdict
import argparse, hashlib, json, os, shutil, time, urllib.request, zipfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

RELEASE = 'https://github.com/DakerDack/cv-finalproject-multitask/releases/download/complete-backup-20261214/'
API = 'https://api.github.com/repos/DakerDack/cv-finalproject-multitask/releases/assets/'
OPENER = urllib.request.build_opener()

def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(8 * 1024**2):
            h.update(chunk)
    return h.hexdigest()

def fetch(url, path, sha=None, size=None, fallback_url=None):
    if path.exists():
        if (size is None or path.stat().st_size == size) and (sha is None or sha_file(path) == sha):
            return
        raise RuntimeError('Existing file differs; preserve it and choose a fresh recovery directory: ' + str(path))
    temporary = path.with_suffix(path.suffix + '.download')
    for attempt in range(5):
        try:
            source_url = fallback_url if fallback_url and attempt % 2 else url
            request = urllib.request.Request(source_url + ('&' if '?' in source_url else '?') + 'backup_restore=' + str(time.time_ns()),
                headers={'User-Agent': 'CV-FinalProject-public-restore', 'Accept': 'application/octet-stream'})
            with OPENER.open(request, timeout=60) as response, temporary.open('wb') as out:
                shutil.copyfileobj(response, out, 8 * 1024**2)
            if size is not None and temporary.stat().st_size != size:
                raise RuntimeError('Downloaded size mismatch')
            if sha is not None and sha_file(temporary) != sha:
                raise RuntimeError('Downloaded SHA256 mismatch')
            temporary.replace(path)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))

def safe_target(root, rel):
    parts = PurePosixPath(rel).parts
    if not parts or any(p in ('..', '.') or ':' in p for p in parts) or PurePosixPath(rel).is_absolute():
        raise RuntimeError('Unsafe manifest path: ' + rel)
    target = root.joinpath(*parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise RuntimeError('Target escapes recovery directory: ' + rel)
    return target

def main():
    global OPENER
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--target', type=Path, required=True, help='Fresh destination directory, outside the original project')
    parser.add_argument('--include', action='append', default=[], help='Restore only a file or directory prefix; repeatable')
    parser.add_argument('--verify-only', action='store_true', help='Download and hash all required objects, without restoring project paths')
    parser.add_argument('--proxy', help='Optional existing HTTP proxy, for example http://127.0.0.1:7890; otherwise use system settings')
    parser.add_argument('--workers', type=int, default=1, choices=range(1, 9), help='Parallel independent asset downloads, 1 to 8')
    args = parser.parse_args()
    if args.proxy:
        OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({'http': args.proxy, 'https': args.proxy}))
    target = args.target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    cache = target / '.cv_backup_downloads'
    cache.mkdir(exist_ok=True)
    manifest_path = args.manifest
    if manifest_path is None:
        manifest_path = cache / 'backup_manifest.json'
        fetch(RELEASE + 'backup_manifest.json', manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    files = [f for f in manifest['files'] if not args.include or any(f['path'] == p.rstrip('/') or f['path'].startswith(p.rstrip('/') + '/') for p in args.include)]
    if not files:
        raise RuntimeError('No files selected')
    by_sha = defaultdict(list)
    for f in files:
        safe_target(target, f['path'])
        by_sha[f['sha256']].append(f)
    groups = defaultdict(list)
    assets = dict(manifest['assets'])
    for sha in by_sha:
        storage = manifest['objects'][sha]['storage']
        if storage['kind'] == 'raw':
            key = 'raw-' + str(storage['asset_id'])
            assets[key] = storage
        else:
            key = storage['asset']
        groups[key].append(sha)
    result = {'status': 'RUNNING', 'anonymous': True, 'selected_files': len(files),
        'selected_logical_bytes': sum(f['bytes'] for f in files), 'manifest_sha256': sha_file(manifest_path),
        'selection_sha256': hashlib.sha256(json.dumps(sorted(f['path'] for f in files)).encode()).hexdigest(),
        'verified_assets': [], 'verified_objects': 0, 'restored_files': 0, 'verify_only': args.verify_only}
    receipt = target / 'RESTORE_VERIFICATION.json'
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding='utf-8'))
        assert all(previous.get(k) == result[k] for k in ['manifest_sha256', 'selection_sha256', 'verify_only']), 'Choose a separate target for a different recovery selection'
        result = previous
        result['status'] = 'RUNNING'
    finished = {a['asset_id']: a for a in result['verified_assets']}
    started = time.time()
    lock = threading.Lock()
    assert len({assets[key]['name'] for key in groups}) == len(groups), 'Asset cache names must be unique'
    def one_group(index, key, hashes):
        asset = assets[key]
        if asset['asset_id'] in finished:
            assert finished[asset['asset_id']]['sha256'] == asset['sha256']
            print('Previously fully verified: ' + asset['name'], flush=True)
            return
        local = cache / asset['name']
        print(f'Downloading/verifying {index}/{len(groups)}: {asset["name"]} ({asset["bytes"] / 1024**2:.1f} MiB)', flush=True)
        fetch(asset['url'], local, asset['sha256'], asset['bytes'], API + str(asset['asset_id']))
        archive = zipfile.ZipFile(local) if any(manifest['objects'][sha]['storage']['kind'] == 'zip' for sha in hashes) else None
        verified_objects = 0
        restored_files = 0
        try:
            for sha in hashes:
                obj = manifest['objects'][sha]
                h = hashlib.sha256()
                length = 0
                open_object = (lambda: archive.open(obj['storage']['member'])) if archive else (lambda: local.open('rb'))
                with open_object() as stream:
                    while chunk := stream.read(8 * 1024**2):
                        h.update(chunk)
                        length += len(chunk)
                assert length == obj['bytes'] and h.hexdigest() == sha, obj['source']
                verified_objects += 1
                if not args.verify_only:
                    for f in by_sha[sha]:
                        destination = safe_target(target, f['path'])
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        if destination.exists():
                            assert destination.is_file() and sha_file(destination) == sha, 'Existing destination differs: ' + str(destination)
                        else:
                            with open_object() as src, destination.open('xb') as dst:
                                shutil.copyfileobj(src, dst, 8 * 1024**2)
                            assert sha_file(destination) == sha, str(destination)
                            os.utime(destination, ns=(f['mtime_ns'], f['mtime_ns']))
                        restored_files += 1
        finally:
            if archive:
                archive.close()
        with lock:
            result['verified_objects'] += verified_objects
            result['restored_files'] += restored_files
            result['verified_assets'].append({'name': asset['name'], 'asset_id': asset['asset_id'],
                'sha256': asset['sha256'], 'bytes': asset['bytes'], 'objects': len(hashes)})
            receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        local.unlink()  # Only this script's verified temporary download, never a project path.
        print('Verified full asset SHA256 and object hashes: ' + asset['name'], flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one_group, index, key, hashes) for index, (key, hashes) in enumerate(sorted(groups.items()), 1)]
        for future in as_completed(futures):
            future.result()
    assert result['verified_objects'] == len(by_sha)
    assert args.verify_only or result['restored_files'] == len(files)
    result['status'] = 'PASS_ANONYMOUS_FULL_PAYLOAD_VERIFICATION' if args.verify_only else 'PASS_ANONYMOUS_RESTORE'
    result['seconds'] = time.time() - started
    receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['status', 'selected_files', 'verified_objects', 'restored_files', 'seconds']}), flush=True)

if __name__ == '__main__':
    main()
