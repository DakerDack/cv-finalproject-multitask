"""Read-only, non-following workspace size inventory."""
from pathlib import Path
from collections import defaultdict
import os, json, time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sizes, counts = defaultdict(int), defaultdict(int)
files, links, errors = [], [], []
started = time.time()
stack = [ROOT]
while stack:
    directory = stack.pop()
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                rel = path.relative_to(ROOT).as_posix()
                try:
                    stat = entry.stat(follow_symlinks=False)
                    if entry.is_symlink() or getattr(stat, 'st_file_attributes', 0) & 0x400:
                        links.append(rel)
                    elif entry.is_dir(follow_symlinks=False):
                        stack.append(path)
                    elif entry.is_file(follow_symlinks=False):
                        files.append({'path': rel, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
                        parts = rel.split('/')
                        for depth in range(1, min(4, len(parts))):
                            key = '/'.join(parts[:depth])
                            sizes[key] += stat.st_size
                            counts[key] += 1
                except OSError as exc:
                    errors.append({'path': rel, 'error': str(exc)})
    except OSError as exc:
        errors.append({'path': directory.relative_to(ROOT).as_posix(), 'error': str(exc)})
result = {'root': str(ROOT), 'files': files, 'links': links, 'errors': errors,
          'bytes': sum(f['bytes'] for f in files), 'count': len(files),
          'directories': [{'path': key, 'bytes': size, 'files': counts[key]}
                          for key, size in sorted(sizes.items(), key=lambda p: -p[1])],
          'seconds': time.time() - started}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'inventory_before.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({key: result[key] for key in ['bytes', 'count', 'links', 'seconds']}, ensure_ascii=False))
print(json.dumps({'error_count': len(errors), 'errors': errors[:6]}, ensure_ascii=False))
print(json.dumps(result['directories'][:30], ensure_ascii=False, indent=2))
