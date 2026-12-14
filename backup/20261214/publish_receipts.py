"""Upload audit/tools; verify server metadata only, without payload downloads."""
from pathlib import Path
import json, zipfile
from github_api import GitHub, PUBLIC
from backup_workspace import upload_asset, get_release

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
audit = json.loads((B / 'CLOUD_BACKUP_FINAL_AUDIT.json').read_text(encoding='utf-8'))
assert audit['status'] == 'PASS_SERVER_VERIFIED_CLOUD_BACKUP_AND_LOCAL_CLEANUP'
bundle = B / 'backup_tools_and_audit_20261214.zip'
with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(B.iterdir()):
        if p.is_file() and p.suffix in {'.py', '.ps1', '.json', '.md', '.cfg'}:
            z.write(p, p.name)
with zipfile.ZipFile(bundle) as z:
    assert z.testzip() is None
gh = GitHub()
release = get_release(gh)
uploaded = {}
for p in [bundle, B / 'CLOUD_BACKUP_FINAL_AUDIT.json', B / 'SERVER_UPLOAD_VERIFICATION.json', ROOT / '数据和测试脚本.zip']:
    name = 'course_data_and_checkers.zip' if p.name == '数据和测试脚本.zip' else p.name
    storage = upload_asset(gh, release, p, name)
    uploaded[name] = storage
body = gh.call('/releases/' + str(release['id']))['body']
body = body.replace('完整下载回验回执另附；本机有价值成果仅在回验通过后移出。', '按用户最新要求不再回下载；以GitHub完整SHA256、大小和上传状态确认备份完整存储后移出本地历史副本。')
footer = '\n\n## 上传核对与本机清理已完成\n\n'
if footer not in body:
    body += footer + f'{audit["server_sha256_verified_payload_assets"]}份有效载荷的GitHub完整SHA256、大小和上传状态均与本地记录一致。按用户要求停止回下载并清除临时副本，不宣称完成全量恢复检查。上传核对后移出本地历史副本，共清理{audit["removed_GiB"]:.2f}GiB原有文件。原始数据、教师文件、最新成果与最终模型仍在本机，模型/总包哈希保持不变。见 `CLOUD_BACKUP_FINAL_AUDIT.json`、`SERVER_UPLOAD_VERIFICATION.json` 和工具审计ZIP。\n\n课程原始数据与检查脚本另提供 `course_data_and_checkers.zip` 直接下载，内容与原始“数据和测试脚本.zip”完全相同。日常接手请下载这个数据ZIP和100MB最终总包，无需先恢复全部历史模型；按源码README通过 --bundle 指定下载的数据ZIP。\n'
    gh.call('/releases/' + str(release['id']), {'body': body}, 'PATCH')
result = {'status': 'PASS_AUDITS_UPLOADED_SERVER_SHA256_VERIFIED', 'assets': uploaded,
    'asset_payload_downloads': False,
    'release_url': PUBLIC + '/releases/tag/complete-backup-20261214'}
(B / 'audit_publication.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'status': result['status'], 'assets': len(uploaded)}, ensure_ascii=False), flush=True)
