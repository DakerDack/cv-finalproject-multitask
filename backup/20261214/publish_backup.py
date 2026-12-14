"""Publish the prepared backup and append current source, without force pushes."""
from pathlib import Path
import argparse, base64, json, hashlib
from github_api import GitHub, PUBLIC
from backup_workspace import upload_asset, get_release, digest

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
TAG = 'complete-backup-20261214'

def read(name):
    return json.loads((B / name).read_text(encoding='utf-8-sig'))

def save(name, value):
    (B / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def publish():
    gh = GitHub()
    release = get_release(gh)
    manifest = read('backup_manifest.json')
    upload_asset(gh, release, ROOT / '数据和测试脚本.zip', 'course_data_and_checkers.zip')
    assets = gh.call('/releases/' + str(release['id']) + '/assets?per_page=100')
    by_name = {a['name']: a for a in assets}
    for name, a in manifest['assets'].items():
        assert by_name[name]['size'] == a['bytes'] and by_name[name]['digest'] == 'sha256:' + a['sha256']
    assert by_name['backup_manifest.json']['digest'] == 'sha256:' + digest(B / 'backup_manifest.json')
    body = f'''# 第5组最终提交与完整工程备份

最新正式提交：课序号02，教师孙玉玺，组长李坦达。最终提交包包含Word/PDF报告、38页PPT/PDF、真实平台视频、修复版源码、冻结权重、65图三JSON及复现证据。

- **优先下载 `CV_FinalDelivery_group05_20261214.zip`**：最终提交总包，100,100,674字节，SHA256 `5cafa5fc242a24a13e93fa67c75966a5af376288f468df6bc4a54180a4d83da1`。
- `report_group05_20261214.docx` / `.pdf`：已填写完整信息的最终报告。
- `source_group05_20261214.zip`：最新修复版源码，依照其中README运行。
- `course_data_and_checkers.zip`：教师原始数据/检查脚本；日常接手只需这个数据ZIP和最终总包，无需先下载全部历史检查点。
- `backup_manifest.json`、`restore_backup.py`、`RECOVERY.md`：全部历史工程的恢复入口。清单包含 **{len(manifest['files']):,}条文件路径**，逻辑字节 **{manifest['logical_bytes']:,}**。
- `project_objects_*.zip`：去重存储的工程对象分包。请使用恢复脚本还原文件名和原始目录；这些是独立ZIP，不是可直接拼接的分卷。

所有原始数据、教师文件、不同阶段模型及中间检查点、配置、日志、逐项验证、图源和各版成果均进入恢复清单；现有历史Release保留。已清掉的第三方复测环境/重复下载和Python字节码不进入工程恢复，版本、官方下载URL及校验记录保留。

本次没有训练、调参或改变最终模型。117张固定开发验证集指标仍为 1.000000 / 0.968044 / 0.789336，不代表隐藏65图成绩。完整下载回验回执另附；本机有价值成果仅在回验通过后移出。
'''
    source_commit = read('source_commit.json')
    release = gh.call('/releases/' + str(release['id']), {'body': body, 'draft': False,
        'target_commitish': source_commit['commit']}, 'PATCH')
    public = gh.call('/releases/tags/' + TAG, anonymous=True)
    assert not public['draft'] and public['id'] == release['id']
    save('public_release.json', {'release_url': public['html_url'], 'id': public['id'],
        'assets': len(assets), 'manifest_sha256': digest(B / 'backup_manifest.json'),
        'source_commit_at_publication': source_commit['commit'],
        'tag_object': gh.call('/git/ref/tags/' + TAG)['object'],
        'status': 'PUBLIC_AWAITING_FULL_DOWNLOAD_CHECK'})
    print(json.dumps(read('public_release.json'), ensure_ascii=False), flush=True)

def commit():
    gh = GitHub()
    manifest = read('backup_manifest.json')
    text_files = {}
    for directory in ['src', 'scripts', 'tests']:
        for p in sorted((ROOT / directory).rglob('*.py')):
            if '__pycache__' not in p.parts:
                text_files[p.relative_to(ROOT).as_posix()] = p.read_text(encoding='utf-8-sig')
    for name in ['app.py', 'requirements.txt', 'AGENTS.md', 'CODEX_MASTER_TASK.md', 'teacher_rubric_checklist.md', '实测检查结果.md', 'README_RESEARCH_20261205.md', 'progress.md', 'delivery/FINAL_AUDIT.md', 'outputs/CHECKPOINTS_ON_GITHUB.md']:
        if (ROOT / name).exists():
            text_files[name] = (ROOT / name).read_text(encoding='utf-8-sig')
    for name in ['artifacts/split_manifest.json', 'artifacts/final_model_20261205_v2.json',
                 'artifacts/initialization/20261205_yolo_course/PROVENANCE.json',
                 'artifacts/initialization/20261205_yolo_course/source_split.json',
                 'artifacts/final_model_20261205_v2/config.json',
                 'artifacts/final_model_20261205_v2/history.csv', 'artifacts/final_model_20261205_v2/MODEL_SELECTION.md',
                 'artifacts/final_model_20261205_v2/pip_freeze.txt', 'artifacts/final_model_20261205_v2/weights_identity.json',
                 'artifacts/final_model_20261205_v2/shared_update_verified.json']:
        p = ROOT / name
        if p.exists():
            text_files[name] = p.read_text(encoding='utf-8-sig')
    for p in sorted(B.iterdir()):
        if p.is_file() and p.suffix in {'.py', '.ps1', '.json', '.md', '.cfg', '.txt'} and p.name not in {'backup_plan.json', 'backup_manifest.json', 'inventory_before.json'} and p.stat().st_size < 3 * 1024**2:
            text_files['backup/20261214/' + p.name] = p.read_text(encoding='utf-8-sig')
    packet = ROOT / 'delivery/final_20261214_v2/第5组期末大作业_多任务计算机视觉智能分析平台'
    import zipfile
    with zipfile.ZipFile(packet / '源码.zip') as source:
        readme_name = next(n for n in source.namelist() if n.endswith('README.md'))
        text_files['docs/FINAL_SOURCE_README_20261214.md'] = source.read(readme_name).decode('utf-8-sig')
    text_files['README.md'] = (ROOT / 'README.md').read_text(encoding='utf-8-sig')
    if not (B / 'CLOUD_BACKUP_FINAL_AUDIT.json').exists():
        original = text_files['README.md']
        first, _, rest = original.partition('\n')
        text_files['README.md'] = first + '\n\n> **第5组最新正式成果与完整历史备份**：[下载最终总包、最终报告及完整工程备份](' + PUBLIC + '/releases/tag/' + TAG + ')；[恢复说明](backup/20261214/RECOVERY.md)。最新源码与冻结模型记录已同步本次版本；模型、数据及历史大文件位于Release，git clone本身不下载这些资产。\n\n' + rest
    before = gh.call('/git/ref/heads/main')['object']['sha']
    previous = read('source_commit.json') if (B / 'source_commit.json').exists() else None
    expected = previous['commit'] if previous else '568972d1d9a204c8580c1a5386716a984aeddb91'
    additive = before != expected or (previous and previous.get('mode') == 'ADDITIVE_PRESERVE_TEAMMATE_EDITS')
    if additive:
        # A teammate may have advanced main during this large upload. Preserve it.
        text_files = {(name if name.startswith('backup/20261214/') else 'versions/20261214/local_snapshot/' + name): body for name, body in text_files.items()}
        remote_readme = gh.call('/contents/README.md?ref=' + before)
        existing = base64.b64decode(remote_readme['content']).decode('utf-8-sig')
        marker = '<!-- group05-cloud-snapshot-20261214 -->'
        if marker not in existing:
            existing += '\n\n' + marker + '\n## 第5组最终提交与完整可恢复备份\n\n[最新正式总包及全部历史工程](' + PUBLIC + '/releases/tag/' + TAG + ')；[恢复说明](backup/20261214/RECOVERY.md)。上传期间main有其他提交，已保留；本机最终源码另存 [2026-12-14版本快照](versions/20261214/local_snapshot/README.md)。\n'
        text_files['README.md'] = existing
    base = gh.call('/git/commits/' + before)['tree']['sha']
    tree = gh.call('/git/trees', {'base_tree': base, 'tree': [{'path': name, 'mode': '100644', 'type': 'blob', 'content': body} for name, body in text_files.items()]}, 'POST')
    commit = gh.call('/git/commits', {'message': 'Publish group 05 final revision, full project recovery and verified space cleanup', 'tree': tree['sha'], 'parents': [before]}, 'POST')
    gh.call('/git/refs/heads/main', {'sha': commit['sha'], 'force': False}, 'PATCH')
    assert gh.call('/git/ref/heads/main', anonymous=True)['object']['sha'] == commit['sha']
    remote_tree = gh.call('/git/trees/' + tree['sha'] + '?recursive=1', anonymous=True)
    remote = {entry['path']: entry['sha'] for entry in remote_tree['tree'] if entry['type'] == 'blob'}
    for name, body in text_files.items():
        raw = body.encode('utf-8')
        sha = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
        assert remote.get(name) == sha, name
    save('source_commit.json', {'status': 'PASS_PUBLIC_COMMIT_ALL_BLOB_HASHES', 'before': before,
        'commit': commit['sha'], 'verified_files': len(text_files), 'url': PUBLIC + '/commit/' + commit['sha'],
        'mode': 'ADDITIVE_PRESERVE_TEAMMATE_EDITS' if additive else 'UPDATE_OWN_PREVIOUS_SNAPSHOT'})
    print(json.dumps(read('source_commit.json'), ensure_ascii=False), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['publish', 'commit'])
    args = parser.parse_args()
    {'publish': publish, 'commit': commit}[args.command]()
