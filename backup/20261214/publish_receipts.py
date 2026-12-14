"""Upload the completed audit/tool bundle, with full public readback verification."""
from pathlib import Path
import json, zipfile, hashlib, urllib.request, time
from github_api import GitHub, OPENER, PUBLIC
from backup_workspace import upload_asset, get_release, digest

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
PUBLIC_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({'http': 'http://127.0.0.1:7890', 'https': 'http://127.0.0.1:7890'}))
audit = json.loads((B / 'CLOUD_BACKUP_FINAL_AUDIT.json').read_text(encoding='utf-8'))
assert audit['status'] == 'PASS_FULL_CLOUD_BACKUP_RESTORE_AND_LOCAL_CLEANUP'
bundle = B / 'backup_tools_and_audit_20261214.zip'
with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(B.iterdir()):
        if p.is_file() and p.suffix in {'.py', '.ps1', '.json', '.md', '.cfg'}:
            z.write(p, p.name)
    for relative in ['full_download_verification/RESTORE_VERIFICATION.json', 'sample_restore/RESTORE_VERIFICATION.json']:
        z.write(B / relative, relative)
with zipfile.ZipFile(bundle) as z:
    assert z.testzip() is None
gh = GitHub()
release = get_release(gh)
uploaded = {}
for p in [bundle, B / 'CLOUD_BACKUP_FINAL_AUDIT.json', B / 'full_download_verification/RESTORE_VERIFICATION.json', ROOT / '数据和测试脚本.zip']:
    name = 'FULL_ANONYMOUS_DOWNLOAD_VERIFICATION.json' if p.name == 'RESTORE_VERIFICATION.json' else ('course_data_and_checkers.zip' if p.name == '数据和测试脚本.zip' else p.name)
    storage = upload_asset(gh, release, p, name)
    request = urllib.request.Request(storage['url'] + '?check=' + str(time.time_ns()), headers={'User-Agent': 'CV-public-final-receipt-check'})
    h = hashlib.sha256()
    count = 0
    with PUBLIC_OPENER.open(request, timeout=60) as response:
        while data := response.read(4 * 1024**2):
            h.update(data)
            count += len(data)
    assert h.hexdigest() == storage['sha256'] and count == storage['bytes']
    uploaded[name] = storage
body = gh.call('/releases/' + str(release['id']))['body']
footer = '\n\n## 完整性回验与本机清理已完成\n\n'
if footer not in body:
    body += footer + f'全部{audit["fully_downloaded_verified_assets"]}个有效载荷资产已匿名全字节下载，并逐项核对{audit["verified_objects"]:,}个内容对象；独立恢复{audit["sample_restored_files"]}个文件成功。随后才移出本地历史副本，共清理{audit["removed_GiB"]:.2f}GiB。原始数据、教师文件、最新成果与最终模型仍在本机，模型/总包哈希保持不变。见 `CLOUD_BACKUP_FINAL_AUDIT.json`、`FULL_ANONYMOUS_DOWNLOAD_VERIFICATION.json` 和工具审计ZIP。\n\n课程原始数据与检查脚本另提供 `course_data_and_checkers.zip` 直接下载，内容与原始“数据和测试脚本.zip”完全相同。日常接手请下载这个数据ZIP和100MB最终总包，无需先恢复全部历史模型；按源码README通过 --bundle 指定下载的数据ZIP。\n'
    gh.call('/releases/' + str(release['id']), {'body': body}, 'PATCH')
result = {'status': 'PASS_AUDITS_PUBLIC_FULL_READBACK', 'assets': uploaded,
    'release_url': PUBLIC + '/releases/tag/complete-backup-20261214'}
(B / 'audit_publication.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'status': result['status'], 'assets': len(uploaded)}, ensure_ascii=False), flush=True)
