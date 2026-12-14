"""Check preserved deliverables and record the completed cloud cleanup."""
from pathlib import Path
import hashlib, json, shutil, zipfile
from datetime import datetime, timezone, timedelta

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
URL = 'https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/complete-backup-20261214'
read = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(8 * 1024**2):
            h.update(chunk)
    return h.hexdigest()

manifest = read(B / 'backup_manifest.json')
full = read(B / 'full_download_verification/RESTORE_VERIFICATION.json')
sample = read(B / 'sample_restore/RESTORE_VERIFICATION.json')
removed = read(B / 'archive_cleanup_receipt.json')
disposable = read(B / 'disposable_cleanup_receipt.json')
assert full['status'] == 'PASS_ANONYMOUS_FULL_PAYLOAD_VERIFICATION'
assert sample['status'] == 'PASS_ANONYMOUS_RESTORE'
assert removed['status'] == 'PASS_ARCHIVED_FILES_REMOVED_AFTER_REMOTE_VERIFICATION'
final = ROOT / 'delivery/final_20261214_v2/第5组期末大作业_多任务计算机视觉智能分析平台.zip'
assert sha(final) == '5cafa5fc242a24a13e93fa67c75966a5af376288f468df6bc4a54180a4d83da1'
model = ROOT / 'artifacts/final_model_20261205_v2/best_joint.pt'
assert sha(model) == 'ed3fa02de9ceda5fcea0fb46994263e33e530754b32b10d6dbe8afbac5887aa4'
with zipfile.ZipFile(final) as archive:
    assert archive.testzip() is None
    assert len(archive.namelist()) == 190
data_files = [f for f in manifest['files'] if f['path'].startswith('data/')]
for f in data_files:
    assert sha(ROOT / f['path']) == f['sha256'], f['path']
total_removed = sum(int(r['bytes']) for r in disposable['records']) + int(removed['bytes_from_plan'])
result = {'status': 'PASS_FULL_CLOUD_BACKUP_RESTORE_AND_LOCAL_CLEANUP', 'release_url': URL,
    'completed_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
    'manifest_sha256': sha(B / 'backup_manifest.json'), 'original_file_paths': len(manifest['files']),
    'unique_objects': len(manifest['objects']), 'logical_bytes': manifest['logical_bytes'],
    'fully_downloaded_verified_assets': len(full['verified_assets']), 'verified_objects': full['verified_objects'],
    'sample_restored_files': sample['restored_files'], 'preserved_data_files_verified': len(data_files),
    'removed_logical_bytes': total_removed, 'removed_GiB': total_removed / 1024**3,
    'drive_D_free_bytes': shutil.disk_usage(ROOT).free,
    'net_drive_D_free_increase_bytes': shutil.disk_usage(ROOT).free - disposable['free_before'],
    'final_package_sha256': sha(final), 'frozen_model_sha256': sha(model),
    'training_or_tuning_performed': False, 'older_public_releases_preserved': True,
    'retained_locally': ['root source/tests/scripts', 'all original teacher files and data',
        'artifacts including the final frozen model', 'all experiment configuration/logs in outputs',
        'latest final package and expanded contents', 'recovery scripts, manifest and verification receipts'],
    'archived_and_removed_locally': ['historical handoff/research/delivery copies', '295 training checkpoint files under outputs',
        'latest report rendering and fresh reproduction duplicate working directories'],
    'excluded_disposable_only': ['fresh .venv', 'verified wheel downloads/duplicate wheel parts', 'failed pip temp/cache', 'Python bytecode']}
(B / 'CLOUD_BACKUP_FINAL_AUDIT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
block = f'''<!-- cloud-backup-20261214 -->
> **第5组最终成果与可恢复备份（2026-12-14）。** [下载最新正式总包、最终报告和完整历史备份]({URL})。最新总包 `CV_FinalDelivery_group05_20261214.zip`，课序号02，教师孙玉玺；包含报告、38页PPT、真实视频、修复源码、冻结模型、65图预测和真实复测记录。
>
> 当前最终模型是共享YOLO11s特征网络与三任务头，117张固定开发验证指标为1.000000 / 0.968044 / 0.789336；本轮没有训练、调参或改变预测。下文ResNet18/FCOS及早期取消项属于日期明确的历史记录，运行以最新总包源码README为准。
>
> 完整备份保留{len(manifest['files']):,}个原始文件路径；全部云端有效载荷已匿名下载并核对SHA256，另实际恢复{sample['restored_files']}个文件。历史大文件已移出本机，原路径可用 [恢复脚本](https://github.com/DakerDack/cv-finalproject-multitask/blob/main/backup/20261214/restore_backup.py) 和 Release 的 `backup_manifest.json` 还原，详见 [恢复说明](https://github.com/DakerDack/cv-finalproject-multitask/blob/main/backup/20261214/RECOVERY.md)。`git clone` 获取源码；模型、数据和历史完整备份从Release恢复。
>
> **组员直接接手**：下载该Release的 `CV_FinalDelivery_group05_20261214.zip` 和 `course_data_and_checkers.zip`，前者有源码及两份所需权重，后者为原始课程数据/检查脚本。按源码README准备环境，以 `--bundle` 指定数据ZIP；无需先下载历次中间模型。仓库源码运行最终平台时显式指定 `--checkpoint artifacts/final_model_20261205_v2/best_joint.pt`，源码ZIP按包内README使用相邻weights默认路径。
>
> 本次共清理约{total_removed / 1024**3:.2f} GiB文件；原始课程数据、教师资料、最终模型及最新总包仍保留本机。以下日期记录是历史状态，当前以本段、最终总包和本次审计为准。
'''
readme = ROOT / 'README.md'
old = readme.read_text(encoding='utf-8-sig')
if '<!-- cloud-backup-20261214 -->' not in old:
    first, _, rest = old.partition('\n')
    readme.write_text(first + '\n\n' + block + '\n' + rest, encoding='utf-8')
audit = ROOT / 'delivery/FINAL_AUDIT.md'
old = audit.read_text(encoding='utf-8-sig')
entry = f'''## 2026-12-14 完整公开备份与空间清理

|项目|状态|证据|
|---|---|---|
|完整历史工程异地备份|PASS|{len(manifest['files']):,}原始路径、{len(manifest['objects']):,}独立内容对象；最新总包及全部历次检查点进入GitHub Release或其既有公开资产，原始路径由backup_manifest.json保留|
|完整公开下载回验|PASS|{len(full['verified_assets'])}个资产全字节匿名下载，逐资产及逐对象SHA256；full_download_verification/RESTORE_VERIFICATION.json|
|实际恢复|PASS|独立目录恢复{sample['restored_files']}文件；sample_restore/RESTORE_VERIFICATION.json及恢复后哈希|
|本地清理|PASS|可重建环境/下载缓存先清；历史成果在回验与本地文件哈希再次一致后删除；总{total_removed:,}字节（{total_removed / 1024**3:.2f}GiB），两类清理回执和逐项计划保留|
|最终成果保护|PASS|最终总包SHA仍5cafa5fc...3da1、190成员CRC通过；冻结权重仍ed3fa02d...7aa4；本机{len(data_files)}个课程数据文件SHA与清单一致；本轮无训练/调参|

恢复入口：{URL}。工具与最终审计：delivery/cloud_backup_20261214/CLOUD_BACKUP_FINAL_AUDIT.json。历史目录移至云端后，旧日志中的本机路径需先按清单恢复；未覆盖任何原始数据、教师文件或成果内容。

'''
if '## 2026-12-14 完整公开备份与空间清理' not in old:
    first, _, rest = old.partition('\n')
    audit.write_text(first + '\n\n' + entry + rest, encoding='utf-8')
with (ROOT / 'progress.md').open('a', encoding='utf-8') as f:
    f.write('\n\n' + entry)
(ROOT / 'outputs/CHECKPOINTS_ON_GITHUB.md').write_text(
    '# 历次训练检查点已归档\n\n完整原文件与原路径保存在 ' + URL + '\n\n'
    '本目录保留实际配置、日志及指标。下载该Release的restore_backup.py与backup_manifest.json：\n\n'
    '```powershell\npython restore_backup.py --manifest backup_manifest.json --target D:/CV_History_Restored --include outputs\n```\n\n'
    '当前最终模型仍在artifacts/final_model_20261205_v2/best_joint.pt；未因清理改动训练结果。\n', encoding='utf-8')
print(json.dumps({k: result[k] for k in ['status', 'removed_GiB', 'drive_D_free_bytes', 'original_file_paths', 'sample_restored_files']}, ensure_ascii=False), flush=True)
