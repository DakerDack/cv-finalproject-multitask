"""Build an audited source archive and a partial/final course delivery package.

Does not choose or freeze a model. Actual packaging requires an existing
validation-selected freeze manifest. --check-structure performs no inference.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
FIXED_SOURCE_FILES = ('README.md', 'requirements.txt', 'app.py',
                      'artifacts/split_manifest.json',
                      'artifacts/environment.json',
                      'artifacts/pip_freeze_platform.txt',
                      'artifacts/pretrained_weights.json',
                      'artifacts/references_verified.json',
                      'artifacts/teacher_sources/checker_source_manifest.json',
                      'artifacts/teacher_sources/report_template.docx',
                      'artifacts/teacher_sources/check_classification_submission.py',
                      'artifacts/teacher_sources/check_detection_submission.py',
                      'artifacts/teacher_sources/check_segmentation_submission.py')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def source_files(root):
    """A positive whitelist: never enumerate the full artifact/data trees."""
    files = [root/name for name in FIXED_SOURCE_FILES]
    for directory in ('src', 'scripts', 'tests'):
        files.extend(sorted((root/directory).glob('*.py')))
    missing = [str(p.relative_to(root)) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing required source files: {missing}')
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f'Unexpected source link outside workspace: {path}')
    return files


def source_archive(root, destination, frozen):
    relocated = {**frozen, 'checkpoint': '../weights/best_joint.pt',
                 'original_training_checkpoint': frozen['checkpoint'],
                 'relocation_note': 'Only the file location changed; final checkpoint SHA256 and frozen threshold remain identical.'}
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in source_files(root):
            bundle.write(path, path.relative_to(root).as_posix())
        bundle.writestr('artifacts/final_model.json', json.dumps(relocated, ensure_ascii=False, indent=2))
        bundle.writestr('PACKAGE_PATHS.md',
            '# 源码包与独立权重路径\n\n'
            'README.md为项目原始运行说明。源码包不包含权重、原始数据、虚拟环境或缓存。\n'
            '请将本源码ZIP解压到总目录下的source目录，使source与weights同级。\n'
            '在source目录执行以下命令；依赖按README安装，课程数据需另行准备。\n\n'
            '```powershell\npython app.py --checkpoint ../weights/best_joint.pt\n'
            'python scripts/export_predictions.py --freeze artifacts/final_model.json --output artifacts/reexport\n```\n\n'
            'artifacts/final_model.json只将冻结权重的位置改为同级相对路径，SHA256与阈值不变。\n'
            '交付包运行平台时请显式传入上面的../weights/best_joint.pt路径；README中的项目内默认路径需要按此调整。\n'
            '重新导出仍须提供真实学号姓名；中性文件及临时alias不满足正式命名要求。\n')
    with zipfile.ZipFile(destination) as bundle:
        names = bundle.namelist()
        assert len(names) == len(set(names))
        assert not any(name.lower().endswith(('.pt', '.pth', '.onnx', '.pyc')) for name in names)
        assert not any(part in {'data', '.vendor', '.venv', '__pycache__', 'outputs', 'weights'}
                       for name in names for part in Path(name).parts)
        allowed = {p.relative_to(root).as_posix() for p in source_files(root)}
        allowed |= {'artifacts/final_model.json', 'PACKAGE_PATHS.md'}
        assert set(names) == allowed, 'Source archive contains unapproved files'
    return names


def copy_material(source, destination, kind):
    if not source.is_file():
        return {'status': 'MISSING', 'source': str(source)}
    if kind in ('docx', 'pptx'):
        required = 'word/document.xml' if kind == 'docx' else 'ppt/presentation.xml'
        with zipfile.ZipFile(source) as package:
            assert required in package.namelist(), f'Invalid {kind}: {source}'
    elif kind == 'pdf':
        with source.open('rb') as stream:
            assert stream.read(5) == b'%PDF-', f'Invalid PDF: {source}'
    elif kind == 'mp4':
        with source.open('rb') as stream:
            assert b'ftyp' in stream.read(64), f'Invalid MP4 container: {source}'
    shutil.copyfile(source, destination)
    return {'status': 'PASS_CONTAINER', 'source': str(source.resolve()), 'file': destination.name,
            'sha256': sha256(destination), 'note': 'Container check is not layout/video authenticity review.'}


def run_logged(command, cwd, env, log_path, timeout=120):
    start = time.perf_counter()
    try:
        result = subprocess.run(command, cwd=cwd, env=env, capture_output=True,
                                text=True, encoding='utf-8', errors='replace', timeout=timeout, check=False)
        text = result.stdout+result.stderr
        status = {'exit_code': result.returncode, 'status': 'PASS' if result.returncode == 0 else 'FAIL'}
    except subprocess.TimeoutExpired as error:
        text = f'Process timed out after {timeout}s: {error}'
        status = {'exit_code': None, 'status': 'FAIL_TIMEOUT'}
    log_path.write_text('Command: '+repr(command)+'\nCWD: '+str(cwd)+'\n'+text, encoding='utf-8')
    status.update(log=str(log_path), elapsed_seconds=time.perf_counter()-start)
    return status


def reproduction_check(source_zip, weights, frozen, root, destination, args):
    """Fresh source extraction, real held-out-image inference, and HTTP startup."""
    destination.mkdir(parents=True, exist_ok=False)
    project = destination/'source'
    project.mkdir()
    with zipfile.ZipFile(source_zip) as bundle:
        for name in bundle.namelist():
            target = (project/name).resolve()
            if not target.is_relative_to(project.resolve()):
                raise ValueError(f'Unsafe source member: {name}')
        bundle.extractall(project)
    (destination/'weights').mkdir()
    local_weights = destination/'weights/best_joint.pt'
    shutil.copyfile(weights, local_weights)
    assert sha256(local_weights) == frozen['sha256']
    env = os.environ.copy()
    # Reuse the selected interpreter/dependencies, never import original project code.
    dependency_root = args.dependency_root
    env['PYTHONPATH'] = str(dependency_root.resolve()) if dependency_root and dependency_root.is_dir() else ''
    env['PYTHONIOENCODING'] = 'utf-8'
    checks = {'environment': 'Fresh source extraction; existing Python/dependencies reused, not a fresh package install.',
              'dependency_root': env['PYTHONPATH'], 'weight_sha256': sha256(local_weights)}
    for script in ('scripts/train.py', 'scripts/evaluate.py', 'scripts/export_predictions.py', 'app.py'):
        name = Path(script).stem+'_help'
        checks[name] = run_logged([sys.executable, script, '--help'], project, env, destination/f'{name}.log')
    split = json.loads((project/'artifacts/split_manifest.json').read_text(encoding='utf-8-sig'))
    iid = int(split['val_ids'][0])
    metadata = json.loads((args.data_root/'train/annotations_classification.json').read_text(encoding='utf-8-sig'))
    info = next(im for im in metadata['images'] if int(im['id']) == iid)
    image_path = (args.data_root/'train'/info['file_name']).resolve()
    inference_code = (
        'import json,sys; from pathlib import Path; import numpy as np; import torch; '
        'from PIL import Image; import src; from src.inference import JointPredictor; '
        'assert Path(src.__file__).resolve().is_relative_to(Path.cwd().resolve()); '
        'torch.set_num_threads(4); p=JointPredictor(sys.argv[1],device=sys.argv[3]); '
        'calls=[0]; h=p.model.backbone.register_forward_hook(lambda *a:calls.__setitem__(0,calls[0]+1)); '
        'r=p.predict(Image.open(sys.argv[2]).convert("RGB"),det_threshold=.25); h.remove(); '
        'assert calls[0]==1 and len(r["scores"])==10 and np.isfinite(r["scores"]).all(); '
        'assert r["mask"].shape==np.asarray(Image.open(sys.argv[2])).shape[:2]; '
        'print(json.dumps({"source_module":str(Path(src.__file__).resolve()),"backbone_calls":calls[0],'
        '"class_scores":r["scores"].tolist(),"detections":len(r["detections"]),'
        '"mask_shape":list(r["mask"].shape),"device":r["device"],'
        '"purpose":"one real held-out sample for packaging reproducibility, not final performance"}))'
    )
    checks['real_validation_inference'] = run_logged(
        [sys.executable, '-c', inference_code, '../weights/best_joint.pt', str(image_path), args.device],
        project, env, destination/'real_validation_inference.log')
    checks['validation_image_id'] = iid
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    log_path = destination/'platform_http.log'
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.Popen([sys.executable, 'app.py', '--checkpoint', '../weights/best_joint.pt',
                                    '--host', '127.0.0.1', '--port', str(port)], cwd=project, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        http = {'status': 'FAIL', 'log': str(log_path), 'url': f'http://127.0.0.1:{port}',
                'scope': 'Server launches from freshly unpacked source and serves HTTP; browser operation checked separately.'}
        try:
            deadline = time.monotonic()+60
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    with opener.open(http['url'], timeout=2) as response:
                        body = response.read()
                        if response.status == 200 and b'gradio' in body.lower():
                            http.update(status='PASS', http_status=200)
                            break
                except (OSError, TimeoutError):
                    pass
                time.sleep(.5)
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        checks['platform_http'] = http
    checks['status'] = 'PASS' if all(v.get('status') == 'PASS' for v in checks.values()
                                    if isinstance(v, dict) and 'status' in v) else 'PARTIAL'
    (destination/'reproduction_manifest.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding='utf-8')
    return checks


def main(args):
    if args.check_structure:
        names = [p.relative_to(ROOT).as_posix() for p in source_files(ROOT)]
        forbidden = ('data/', '.vendor/', 'outputs/', 'weights/', 'artifacts/SYNTHETIC')
        assert not any(name.startswith(forbidden) for name in names)
        print(json.dumps({'status': 'PASS_STRUCTURE_ONLY', 'source_members': names,
                          'final_model_freeze_required_for_actual_package': True,
                          'inference_or_final_package_created': False}, ensure_ascii=False, indent=2))
        return
    if not args.freeze:
        raise ValueError('Actual packaging requires --freeze; use --check-structure before model selection')
    frozen = json.loads(args.freeze.read_text(encoding='utf-8-sig'))
    checkpoint = Path(frozen['checkpoint'])
    assert sha256(checkpoint) == frozen['sha256'], 'Frozen checkpoint mismatch'
    if args.group_number and not args.group_number.isdigit():
        raise ValueError('--group-number must be the actual numeric course group')
    if re.search(r'[<>:"/\\|?*]', args.project_name):
        raise ValueError('--project-name contains characters invalid in a folder name')
    suffix = datetime.now().strftime('%Y%m%d_%H%M%S')
    label = f'第{args.group_number}组期末大作业' if args.group_number else '资料待确认_期末大作业'
    package = args.output_root.resolve()/f'{label}_{args.project_name}_{suffix}'
    package.mkdir(parents=True, exist_ok=False)
    (package/'weights').mkdir()
    weight = package/'weights/best_joint.pt'
    shutil.copyfile(checkpoint, weight)
    assert sha256(weight) == frozen['sha256']
    source_zip = package/'源码.zip'
    members = source_archive(ROOT, source_zip, frozen)
    materials = {}
    report_prefix = f'第{args.group_number}组' if args.group_number else '资料待确认_'
    for key, source, filename, kind in [
        ('report_word', args.report_docx, report_prefix+'项目设计报告.docx', 'docx'),
        ('report_pdf', args.report_pdf, report_prefix+'项目设计报告.pdf', 'pdf'),
        ('presentation', args.pptx, '汇报.pptx', 'pptx'),
        ('authentic_video', args.video, '演示视频.mp4', 'mp4')]:
        materials[key] = copy_material(source, package/filename, kind)
    predictions = package/'predictions'
    predictions.mkdir()
    prediction_names = []
    for task in ('classification', 'detection', 'segmentation'):
        candidates = list(args.predictions_dir.glob(f'*{task}_predictions.json'))
        if len(candidates) != 1:
            materials[task+'_predictions'] = {'status': 'MISSING_OR_AMBIGUOUS', 'count': len(candidates)}
            continue
        source = candidates[0]
        shutil.copyfile(source, predictions/source.name)
        prediction_names.append(source.name)
        materials[task+'_predictions'] = {'status': 'COPIED_PENDING_CHECK', 'file': source.name,
                                         'sha256': sha256(predictions/source.name)}
    export_path = args.predictions_dir/'export_manifest.json'
    export_verified = False
    if export_path.is_file():
        export = json.loads(export_path.read_text(encoding='utf-8-sig'))
        assert export['checkpoint_sha256'] == frozen['sha256'], 'Predictions are from a different checkpoint'
        assert export['coverage']['processed'] == 65, 'Test export did not process all 65 images'
        for task in ('classification', 'detection', 'segmentation'):
            if 'file' in materials[task+'_predictions']:
                assert materials[task+'_predictions']['sha256'] == export['files'][task]['sha256'], 'Prediction bytes changed after audited export'
        export_verified = len(prediction_names) == 3
        shutil.copyfile(export_path, predictions/'export_manifest.json')
    formal_names = (len(prediction_names) == 3 and all(re.fullmatch(r'[0-9]+_[^_\s]+_(classification|detection|segmentation)_predictions\.json', name)
                    and not name.startswith('0_') and '_待定_' not in name for name in prediction_names))
    formal_names = formal_names and len({name.rsplit('_', 2)[0] for name in prediction_names}) == 1
    naming_status = 'PASS' if args.group_number and formal_names else 'BLOCKED_IDENTITY_PENDING'
    (predictions/'README_命名待确认.md').write_text(
        '# 预测文件说明\n\n正式提交必须使用指定成员真实学号与姓名统一前缀。中性文件仅为内部真实模型产物。\n'
        '不得提交0_待定或合成schema单元测试文件；当前命名状态：'+naming_status+'。\n', encoding='utf-8')
    reproduction = reproduction_check(source_zip, weight, frozen, ROOT,
                                      ROOT/'artifacts/reproductions'/package.name, args)
    # Run original official checkers on exactly the JSON bytes copied to the package.
    from scripts.export_predictions import official_checkers
    copied = {task: predictions/materials[task+'_predictions']['file'] for task in
              ('classification', 'detection', 'segmentation') if 'file' in materials[task+'_predictions']}
    format_logs = ROOT/'artifacts/reproductions'/package.name/'copied_prediction_checks'
    format_logs.mkdir()
    checker_status = official_checkers(copied, ROOT/'artifacts/teacher_sources', format_logs, formal_names)
    evidence = package/'evidence'
    evidence.mkdir()
    for name in ('environment.json', 'pip_freeze_platform.txt', 'pretrained_weights.json',
                 'references_verified.json'):
        shutil.copyfile(ROOT/'artifacts'/name, evidence/name)
    shutil.copyfile(ROOT/'artifacts/teacher_sources/checker_source_manifest.json',
                    evidence/'checker_source_manifest.json')
    training_evidence = []
    for run in args.training_run:
        if not (run/'config.json').is_file():
            raise FileNotFoundError(f'Training run config missing: {run}')
        target = evidence/'training'/run.name
        target.mkdir(parents=True, exist_ok=False)
        for name in ('config.json', 'history.csv', 'best_metrics.json'):
            source = run/name
            if source.is_file():
                shutil.copyfile(source, target/name)
        training_evidence.append({'run': run.name,
                                  'files': {p.name: sha256(p) for p in target.iterdir() if p.is_file()}})
    reproduction_root = ROOT/'artifacts/reproductions'/package.name
    for path in [reproduction_root/'reproduction_manifest.json',
                 reproduction_root/'real_validation_inference.log', reproduction_root/'platform_http.log',
                 *format_logs.glob('official_*_checker.log')]:
        shutil.copyfile(path, evidence/path.name)
    required_pass = (export_verified and len(copied) == 3 and all(v['status'] == 'PASS' for v in checker_status.values())
                     and all(materials[k]['status'] == 'PASS_CONTAINER' for k in
                             ('report_word', 'report_pdf', 'presentation', 'authentic_video'))
                     and reproduction['status'] == 'PASS')
    # Rendering QA and authenticity are separate evidence, never implied by containers.
    status = 'READY_FOR_FINAL_AUDIT' if required_pass and naming_status == 'PASS' else 'PARTIAL'
    manifest = {'status': status, 'not_a_full_rubric_acceptance': True,
                'naming_status': naming_status, 'source_zip_sha256': sha256(source_zip),
                'source_members': members, 'checkpoint_sha256': frozen['sha256'],
                'training_text_evidence': training_evidence,
                'prediction_export_manifest_verified': export_verified,
                'weights_policy': 'Weights are independent in total package weights/; never inside 源码.zip.',
                'materials': materials, 'official_checkers_on_copied_predictions': checker_status,
                'reproduction': reproduction,
                'pending': ['Final rubric review, report page rendering QA and real-video authenticity evidence must be checked separately.']}
    (package/'PACKAGE_AUDIT.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (package/'提交前必读.md').write_text(
        '# 提交前状态：'+status+'\n\n'
        '组号、成员、学号姓名待确认时本目录是PARTIAL内部包，不能视为符合最终命名。\n'
        '源码.zip不含数据、权重、.vendor、环境或缓存。独立weights/best_joint.pt为同一冻结联合模型。\n'
        '将源码解压为source/，在source目录按PACKAGE_PATHS.md使用相邻weights；README原样保留。\n'
        'PACKAGE_AUDIT.json记录真实复现和格式检查；单图复现不是正式性能实验。\n'
        '正式模型性能见独立完整117图评价。官方checker只证明格式，隐藏测试成绩未知。\n'
        '不得把容器可读取当作报告逐页排版、PPT质量或视频真实性已验收。\n', encoding='utf-8')
    checksums = {str(p.relative_to(package).as_posix()): sha256(p) for p in package.rglob('*') if p.is_file()}
    (package/'CHECKSUMS.json').write_text(json.dumps(checksums, ensure_ascii=False, indent=2), encoding='utf-8')
    package_zip = Path(str(package)+'.zip')
    with zipfile.ZipFile(package_zip, 'x', zipfile.ZIP_DEFLATED) as archive:
        for path in package.rglob('*'):
            if path.is_file():
                archive.write(path, Path(package.name)/path.relative_to(package))
    print(json.dumps({'status': status, 'package_directory': str(package),
                      'package_zip': str(package_zip), 'naming_status': naming_status}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-structure', action='store_true', help='Read-only whitelist check; no freeze, packaging or inference')
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--output-root', type=Path, default=ROOT/'delivery/packages')
    parser.add_argument('--project-name', default='多任务计算机视觉智能分析平台')
    parser.add_argument('--group-number')
    parser.add_argument('--report-docx', type=Path, default=ROOT/'delivery/documents/report.docx')
    parser.add_argument('--report-pdf', type=Path, default=ROOT/'delivery/documents/report.pdf')
    parser.add_argument('--pptx', type=Path, default=ROOT/'delivery/presentation/report.pptx')
    parser.add_argument('--video', type=Path, default=ROOT/'delivery/platform/demo.mp4')
    parser.add_argument('--predictions-dir', type=Path, default=ROOT/'artifacts/final_test_predictions')
    parser.add_argument('--training-run', type=Path, action='append', default=[],
                        help='Repeat for final fine-tuning/baseline runs; copy config/history/best_metrics text to total-package evidence')
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--dependency-root', type=Path, default=ROOT/'.vendor')
    parser.add_argument('--device', default='cpu', help='Device for the one-image packaging reproducibility check')
    main(parser.parse_args())
