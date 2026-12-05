"""Export test predictions only after validation-based final-model freezing.

Default names are internal artifacts; official student-prefixed names require
the real designated member's ID and name. Placeholder aliases only test format.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from src.data import read_annotations
from src.inference import JointPredictor, mask_to_polygons


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def serialize_predictions(records, task):
    """Preserve exactly three numeric decimal places only for required scores."""
    rows = []
    for record in records:
        iid = int(record['image_id'])
        if task == 'classification':
            scores = ', '.join(f'{float(score):.3f}' for score in record['scores'])
            rows.append(f'  {{"image_id": {iid}, "scores": [{scores}]}}')
        elif task == 'detection':
            bbox = json.dumps(record['bbox'], allow_nan=False)
            rows.append(f'  {{"image_id": {iid}, "category_id": {record["category_id"]}, '
                        f'"bbox": {bbox}, "score": {float(record["score"]):.3f}}}')
        elif task == 'segmentation':
            rows.append('  '+json.dumps(record, ensure_ascii=False, allow_nan=False))
        else:
            raise ValueError(f'Unknown task: {task}')
    return '[\n'+',\n'.join(rows)+'\n]\n' if rows else '[]\n'


def official_checkers(files, checker_root, out, real_names):
    statuses = {}
    for task, prediction in files.items():
        checked_path = prediction
        if not real_names:
            alias_dir = out/'format_check_aliases'
            alias_dir.mkdir(exist_ok=True)
            checked_path = alias_dir/f'0_待定_{task}_predictions.json'
            shutil.copyfile(prediction, checked_path)
        checker = checker_root/f'check_{task}_submission.py'
        result = subprocess.run([sys.executable, str(checker.resolve()), str(checked_path.resolve())],
                                capture_output=True, encoding='utf-8', errors='replace', check=False)
        message = ('正式姓名文件检查\n' if real_names else
                   '仅内部格式测试：0_待定为临时alias，不是真实学号姓名，不得作为最终提交命名。\n')
        log = message + f'Checker: {checker.resolve()}\nPrediction: {checked_path.resolve()}\n'
        log += result.stdout + result.stderr + f'\nExit code: {result.returncode}\n'
        (out/f'official_{task}_checker.log').write_text(log, encoding='utf-8')
        statuses[task] = {'exit_code': result.returncode,
                          'status': 'PASS' if result.returncode == 0 else 'FAIL',
                          'checker_sha256': sha256(checker),
                          'checked_placeholder_alias': not real_names}
    return statuses


def main(args):
    if bool(args.student_id) != bool(args.student_name):
        raise ValueError('Provide both real --student-id and --student-name, or neither')
    real_names = bool(args.student_id)
    if real_names:
        if not re.fullmatch(r'[0-9]+', args.student_id) or not re.fullmatch(r'[^_\s]+', args.student_name):
            raise ValueError('Student ID must be digits; name cannot contain whitespace or underscore')
    frozen = json.loads(args.freeze.read_text(encoding='utf-8-sig'))
    checkpoint = Path(frozen['checkpoint'])
    if sha256(checkpoint) != frozen['sha256']:
        raise ValueError('Frozen checkpoint SHA256 mismatch; refusing test inference')
    threshold = float(frozen['det_threshold'])
    if not 0 <= threshold <= 1:
        raise ValueError('Frozen detection threshold must be within [0, 1]')
    files, images = read_annotations(args.data_root, 'test')
    assert len(images) == 65
    assert not files['classification'].get('image_labels')
    assert not files['detection'].get('annotations') and not files['segmentation'].get('annotations')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    predictor = JointPredictor(checkpoint, device=args.device)
    calls = [0]
    def count_forward(module, inputs, outputs):
        calls[0] += 1
    handle = predictor.model.backbone.register_forward_hook(count_forward)
    predictions = {task: [] for task in ('classification', 'detection', 'segmentation')}
    processed, no_detection, no_segmentation = [], [], []
    for iid, info in sorted(images.items()):
        bgr = cv2.imread(str(args.data_root/'test'/info['file_name']))
        if bgr is None:
            raise ValueError(f'Cannot read test image_id={iid}')
        result = predictor.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), det_threshold=threshold)
        predictions['classification'].append({'image_id': iid, 'scores': result['scores']})
        for row in result['detections']:
            x0, y0, x1, y1, score, cls = row
            predictions['detection'].append({'image_id': iid, 'category_id': int(cls)+1,
                                             'bbox': [float(x0), float(y0), float(x1-x0), float(y1-y0)],
                                             'score': float(score)})
        regions = mask_to_polygons(result['mask'])
        predictions['segmentation'].extend({'image_id': iid, **region} for region in regions)
        if not len(result['detections']):
            no_detection.append(iid)
        if not regions:
            no_segmentation.append(iid)
        processed.append(iid)
        print(f'Test inference {len(processed)}/65, image_id={iid}', flush=True)
    handle.remove()
    assert calls[0] == len(processed) == len(set(processed)) == 65
    assert set(processed) == set(images)
    assert sha256(checkpoint) == frozen['sha256'], 'Checkpoint changed during frozen export'
    paths = {}
    prefix = f'{args.student_id}_{args.student_name}_' if real_names else ''
    for task, records in predictions.items():
        paths[task] = out/f'{prefix}{task}_predictions.json'
        paths[task].write_text(serialize_predictions(records, task), encoding='utf-8')
    statuses = official_checkers(paths, args.checker_root, out, real_names)
    manifest = {
        'generated_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'freeze': str(args.freeze.resolve()), 'freeze_sha256': sha256(args.freeze),
        'checkpoint': str(checkpoint.resolve()), 'checkpoint_sha256': frozen['sha256'],
        'det_threshold': threshold, 'imgsz': predictor.imgsz, 'device': str(predictor.device),
        'backbone_forward_calls': calls[0], 'processed_image_ids': processed,
        'coverage': {'processed': 65, 'classification_records': len(predictions['classification']),
                     'detection_records': len(predictions['detection']),
                     'segmentation_records': len(predictions['segmentation']),
                     'images_without_detections': no_detection, 'images_without_segmentation': no_segmentation},
        'files': {task: {'path': str(path), 'sha256': sha256(path)} for task, path in paths.items()},
        'official_checkers': statuses,
        'submission_naming_status': 'PASS' if real_names else 'BLOCKED: real designated student ID/name missing; neutral files and placeholder aliases are internal only',
        'hidden_test_score': 'UNKNOWN: course hidden ground truth not available; checker PASS only establishes format',
    }
    (out/'export_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Official format checks:', {k: v['status'] for k, v in statuses.items()})
    if any(value['status'] != 'PASS' for value in statuses.values()):
        raise SystemExit('Official checker failure; inspect saved logs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True, help='Validation-selected final_model.json with checkpoint, sha256, det_threshold')
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checker-root', type=Path, default=Path('artifacts/teacher_sources'))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--student-id')
    parser.add_argument('--student-name')
    main(parser.parse_args())
