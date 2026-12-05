"""CPU-only post-hoc diagnostics of already saved fixed-validation predictions.

Candidate explanations describe overlaps/confidences, never causal mechanisms or
recoverable TP counts. No model is loaded, trained, or changed.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.data import CLASS_NAMES
from src.metrics import box_iou_np

ROOT = Path(__file__).resolve().parents[1]
EXPLANATIONS = {
    'same_class_high_score_claimed_elsewhere': '同类高分重合候选已匹配其他真值（匹配竞争）',
    'same_class_low_score_overlap': '同类低分候选与真值IoU≥0.5',
    'other_class_high_score_overlap': '其他类高分候选与真值IoU≥0.5',
    'same_class_localization_candidate': '同类最大IoU在[0.1,0.5)的定位候选',
    'no_nearby_candidate': '已保存候选中无上述邻近证据',
}
AREA_BINS = ('small_native_lt_32_squared', 'medium_native_32_to_96_squared', 'large_native_ge_96_squared')


def divide(a, b):
    return float(a/b) if b else None


def area_bin(area):
    """Use the original annotation w*h, never restored float32 xyxy differences."""
    return AREA_BINS[0] if area < 32**2 else AREA_BINS[1] if area < 96**2 else AREA_BINS[2]


def match_image(record, threshold=.25):
    """Confidence-ranked one-to-one matches at the operating threshold."""
    gt = np.asarray(record['gt_boxes'], np.float32).reshape(-1, 4)
    labels = np.asarray(record['gt_labels'], np.int64)
    predictions = np.asarray(record['detections'], np.float32).reshape(-1, 6)
    if 'gt_native_bbox_areas' not in record:
        raise ValueError('Native areas required; analyze() loads original teacher bbox areas for old records')
    native_areas = record['gt_native_bbox_areas']
    assert len(native_areas) == len(gt) and all(np.isfinite(a) and a > 0 for a in native_areas)
    pair_iou = box_iou_np(predictions[:, :4], gt)
    matched_gt, matched_predictions = {}, {}
    class_counts = {c: Counter(TP=0, FP=0, FN=0) for c in range(10)}
    for pi in np.argsort(-predictions[:, 4], kind='stable'):
        if predictions[pi, 4] < threshold:
            continue
        category = int(predictions[pi, 5])
        candidates = np.where(labels == category)[0]
        candidates = [int(index) for index in candidates if int(index) not in matched_gt]
        if candidates:
            gi = max(candidates, key=lambda index: pair_iou[pi, index])
            if pair_iou[pi, gi] >= .5:
                matched_gt[gi] = int(pi)
                matched_predictions[int(pi)] = gi
                class_counts[category]['TP'] += 1
                continue
        class_counts[category]['FP'] += 1
    area_counts = {name: Counter(TP=0, FN=0, GT=0) for name in AREA_BINS}
    missed = []
    for gi, (box, category) in enumerate(zip(gt, labels)):
        category = int(category)
        bucket = area_bin(native_areas[gi])
        area_counts[bucket]['GT'] += 1
        if gi in matched_gt:
            area_counts[bucket]['TP'] += 1
            continue
        class_counts[category]['FN'] += 1
        area_counts[bucket]['FN'] += 1
        same = predictions[:, 5] == category
        high = predictions[:, 4] >= threshold
        low = ~high
        ious = pair_iou[:, gi]
        competing = np.where(same & high & (ious >= .5))[0]
        low_overlap = np.where(same & low & (ious >= .5))[0]
        wrong_overlap = np.where(~same & high & (ious >= .5))[0]
        same_indices = np.where(same)[0]
        same_best = int(same_indices[np.argmax(ious[same_indices])]) if len(same_indices) else None
        max_same_iou = float(ious[same_best]) if same_best is not None else 0.
        if len(competing):
            explanation = 'same_class_high_score_claimed_elsewhere'
            pi = int(competing[np.argmax(ious[competing])])
            assert pi in matched_predictions, 'Unmatched eligible high-score prediction should have matched this GT'
        elif len(low_overlap):
            explanation = 'same_class_low_score_overlap'
            pi = int(low_overlap[np.argmax(predictions[low_overlap, 4])])
        elif len(wrong_overlap):
            explanation = 'other_class_high_score_overlap'
            pi = int(wrong_overlap[np.argmax(predictions[wrong_overlap, 4])])
        elif .1 <= max_same_iou < .5:
            explanation = 'same_class_localization_candidate'
            pi = same_best
        else:
            explanation = 'no_nearby_candidate'
            pi = same_best
        evidence = None if pi is None else {
            'prediction_index': int(pi), 'category_id': int(predictions[pi, 5])+1,
            'class_name': CLASS_NAMES[int(predictions[pi, 5])],
            'score': float(predictions[pi, 4]), 'IoU': float(ious[pi]),
            'box_xyxy_native': predictions[pi, :4].astype(float).tolist(),
            'already_matched_GT_index': matched_predictions.get(int(pi))}
        missed.append({'image_id': int(record['image_id']), 'GT_index': gi,
                       'category_id': category+1, 'name': CLASS_NAMES[category],
                       'box_xyxy_native': box.astype(float).tolist(), 'native_area': native_areas[gi],
                       'native_area_bin': bucket, 'candidate_explanation': explanation,
                       'max_same_class_IoU': max_same_iou, 'candidate': evidence,
                       'overlap_flags': {'same_class_low_score_IoU_ge_0.5': bool(len(low_overlap)),
                                         'other_class_high_score_IoU_ge_0.5': bool(len(wrong_overlap)),
                                         'same_class_high_score_IoU_ge_0.5': bool(len(competing))}})
    return class_counts, area_counts, missed


def analyze(evaluation, split_file, data_root=ROOT/'data'):
    metrics_path = evaluation/'metrics.json'
    records_path = evaluation/'validation_predictions_and_truth.json'
    metrics = json.loads(metrics_path.read_text(encoding='utf-8-sig'))
    records = json.loads(records_path.read_text(encoding='utf-8-sig'))
    split = json.loads(split_file.read_text(encoding='utf-8-sig'))
    ids = [int(record['image_id']) for record in records]
    assert len(ids) == len(set(ids)) == metrics['validation_images'] == 117
    assert set(ids) == set(split['val_ids']) and set(ids).isdisjoint(split['train_ids'])
    if 'split_sha256' in metrics:
        import hashlib
        assert metrics['split_sha256'] == hashlib.sha256(split_file.read_bytes()).hexdigest()
    area_source = {'records_from_saved_native_area_field': 0,
                   'records_from_original_teacher_annotations': 0,
                   'fallback_annotation_file': None,
                   'rounding_or_restored_xyxy_area_used': False}
    originals = None
    for record in records:
        if 'gt_native_bbox_areas' in record:
            area_source['records_from_saved_native_area_field'] += 1
            continue
        if originals is None:
            annotation_path = data_root/'train/annotations_detection.json'
            annotations = json.loads(annotation_path.read_text(encoding='utf-8-sig'))
            originals = defaultdict(list)
            for annotation in annotations['annotations']:
                originals[int(annotation['image_id'])].append(annotation)
            area_source['fallback_annotation_file'] = str(annotation_path.resolve())
        ordered = originals[int(record['image_id'])]
        assert len(ordered) == len(record['gt_boxes'])
        assert [int(a['category_id'])-1 for a in ordered] == record['gt_labels'], 'Original annotation order differs'
        record['gt_native_bbox_areas'] = [a['bbox'][2]*a['bbox'][3] for a in ordered]
        area_source['records_from_original_teacher_annotations'] += 1
    detection = {c: Counter(TP=0, FP=0, FN=0) for c in range(10)}
    by_area = {name: Counter(TP=0, FN=0, GT=0) for name in AREA_BINS}
    fn_records = []
    for record in records:
        counts, areas, missed = match_image(record)
        for c in range(10):
            detection[c].update(counts[c])
        for name in AREA_BINS:
            by_area[name].update(areas[name])
        fn_records.extend(missed)
    classification = []
    segmentation = []
    detection_classes = []
    for c, name in enumerate(CLASS_NAMES):
        expected = metrics['detection'][c]
        assert all(detection[c][key] == expected[key] for key in ('TP', 'FP', 'FN')), (name, detection[c], expected)
        assert detection[c]['TP']+detection[c]['FN'] == expected['GT']
        class_missed = [fn for fn in fn_records if fn['category_id'] == c+1]
        decomposition = Counter(fn['candidate_explanation'] for fn in class_missed)
        assert sum(decomposition.values()) == detection[c]['FN']
        detection_classes.append({'category_id': c+1, 'name': name, 'AP50': expected['AP50'],
                                  'GT': expected['GT'], **dict(detection[c]),
                                  'recall': divide(detection[c]['TP'], expected['GT']),
                                  'FN_candidate_decomposition': {key: decomposition[key] for key in EXPLANATIONS}})
        errors = {'FN': [], 'FP': []}
        counts = Counter(TP=0, FP=0, FN=0, TN=0)
        for record in records:
            truth = bool(record['class_targets'][c])
            score = float(record['class_scores'][c])
            predicted = score >= .5
            kind = ('TP' if truth else 'FP') if predicted else ('FN' if truth else 'TN')
            counts[kind] += 1
            if kind in errors:
                errors[kind].append({'image_id': int(record['image_id']), 'score': score})
        assert all(counts[key] == metrics['classification'][c][key] for key in ('TP', 'FP', 'FN', 'TN'))
        classification.append({'category_id': c+1, 'name': name, 'AP': metrics['classification'][c]['AP'],
                               **dict(counts), 'false_negative_images': errors['FN'], 'false_positive_images': errors['FP']})
        s = metrics['segmentation'][c]
        for source, target in [('class_tp', 'TP'), ('class_fp', 'FP'), ('class_fn', 'FN'), ('gt_pixels', 'GT_pixels')]:
            assert sum(r['segmentation'][source][c] for r in records) == s[target], (name, source)
        examples = []
        for record in records:
            seg = record['segmentation']
            if seg['class_fn'][c] or seg['class_fp'][c]:
                examples.append({'image_id': int(record['image_id']), 'GT_pixels': seg['gt_pixels'][c],
                                 'FN_pixels': seg['class_fn'][c], 'FP_pixels': seg['class_fp'][c],
                                 'FN_per_GT': divide(seg['class_fn'][c], seg['gt_pixels'][c])})
        segmentation.append({'category_id': c+1, 'name': name, 'IoU': s['IoU'],
                             'GT_pixels': s['GT_pixels'], 'TP_pixels': s['TP'], 'FN_pixels': s['FN'], 'FP_pixels': s['FP'],
                             'undersegmentation_FN_per_GT': divide(s['FN'], s['GT_pixels']),
                             'oversegmentation_FP_per_GT': divide(s['FP'], s['GT_pixels']),
                             'predicted_to_GT_pixel_ratio': divide(s['TP']+s['FP'], s['GT_pixels']),
                             'largest_FN_pixel_examples': sorted(examples, key=lambda item: -item['FN_pixels'])[:3],
                             'largest_FP_pixel_examples': sorted(examples, key=lambda item: -item['FP_pixels'])[:3]})
    totals = Counter()
    for values in detection.values():
        totals.update(values)
    all_decompositions = Counter(fn['candidate_explanation'] for fn in fn_records)
    assert len(fn_records) == totals['FN'] == sum(all_decompositions.values())
    assert sum(values['GT'] for values in by_area.values()) == sum(c['GT'] for c in detection_classes)
    assert sum(values['TP'] for values in by_area.values()) == totals['TP']
    assert sum(values['FN'] for values in by_area.values()) == totals['FN']
    image_fn_counts = Counter(fn['image_id'] for fn in fn_records)
    return {
        'purpose': 'Post-hoc saved validation-output observation only; no model loading, training, test-image access or causal claim.',
        'evaluation_directory': str(evaluation.resolve()), 'checkpoint_sha256': metrics['checkpoint_sha256'],
        'validation_images': 117, 'classification_map': metrics['classification_map'],
        'detection_map50': metrics['detection_map50'], 'segmentation_miou': metrics['segmentation_miou'],
        'thresholds': {'classification': .5, 'detection_operating_confidence': .25, 'matching_IoU': .5,
                        'saved_detection_confidence_floor': .001},
        'native_GT_area_source': area_source,
        'classification': classification, 'segmentation': segmentation,
        'detection': {'totals': {**dict(totals), 'recall': divide(totals['TP'], totals['TP']+totals['FN'])},
                      'classes': detection_classes,
                      'FN_candidate_decomposition': {key: all_decompositions[key] for key in EXPLANATIONS},
                      'FN_candidate_labels_zh': EXPLANATIONS,
                      'native_area_bins': {name: {**dict(values), 'recall': divide(values['TP'], values['GT'])}
                                           for name, values in by_area.items()},
                      'images_with_most_FN': [{'image_id': iid, 'FN': n} for iid, n in image_fn_counts.most_common(5)],
                      'FN_records': fn_records},
        'conservation_assertions': 'PASS: every class TP/FP/FN and classification confusion equals metrics.json; segmentation counts sum to global totals; area bins and disjoint FN decomposition conserve all GT/TP/FN.',
        'limitations': ['FN category order is matching competition, low-score same-class overlap, wrong-class high-score overlap, same-class IoU [0.1,0.5), no listed evidence. Each FN has exactly one primary category; overlap flags retain other observations.',
                       'One low-score or wrong-class prediction may support observations for multiple FN; these are not additional TP or a promised threshold-recovery count.',
                       'Same-class high-score boxes already assigned to another GT have a separate competition category so they are not falsely called absent.',
                       'Only post-NMS top-k/max-det-truncated predictions saved by evaluation are visible; omitted raw candidates cannot be diagnosed.',
                       'Area bins use original teacher bbox w*h (saved field or original annotation fallback), never inverse-transformed float32 xyxy areas; this is not resized feature-space area or COCO area-specific AP.',
                       'Segmentation FN/GT and FP/GT describe omitted and extra pixels; they do not establish a causal boundary/representation mechanism.']}


def markdown(report):
    d = report['detection']
    lines = ['# 保存验证结果的后验错误诊断', '',
             f"同一117图固定验证集：分类Macro-mAP={report['classification_map']:.6f}，检测AP50={report['detection_map50']:.6f}，分割前景mIoU={report['segmentation_miou']:.6f}。", '',
             '检测在置信度0.25、IoU0.5下按同图同类分数降序一对一匹配。以下为观察及候选解释，不是因果结论。', '',
             f"总体TP={d['totals']['TP']}，FP={d['totals']['FP']}，FN={d['totals']['FN']}；召回={d['totals']['recall']:.4f}。", '',
             '| FN候选分解（互斥主类别） | 数量 |', '|---|---:|']
    lines.extend(f'| {EXPLANATIONS[key]} | {value} |' for key, value in d['FN_candidate_decomposition'].items())
    lines += ['', '同一低分候选可为多个FN提供邻近证据，因此该计数不能解释成降阈值可回收的TP数量。', '',
              '| 原图GT面积 | GT | TP | FN | Recall |', '|---|---:|---:|---:|---:|']
    for key, values in d['native_area_bins'].items():
        recall = 'N/A' if values['recall'] is None else f"{values['recall']:.4f}"
        lines.append(f"| {key} | {values['GT']} | {values['TP']} | {values['FN']} | {recall} |")
    lines += ['', '面积分组统计为原图框召回，不是COCO面积分组AP，也不是384/512/640输入空间中的大小。', '',
              '## 检测的具体短板', '']
    for row in sorted(d['classes'], key=lambda item: item['AP50'])[:3]:
        examples = [fn for fn in d['FN_records'] if fn['category_id'] == row['category_id']][:2]
        lines.append(f"- {row['name']}：AP50={row['AP50']:.4f}，TP/FP/FN={row['TP']}/{row['FP']}/{row['FN']}。")
        for example in examples:
            candidate = example['candidate']
            evidence = '无同类候选' if candidate is None else f"候选类别={candidate['class_name']}，score={candidate['score']:.4f}，IoU={candidate['IoU']:.4f}"
            lines.append(f"  image_id={example['image_id']}、GT_index={example['GT_index']}：{EXPLANATIONS[example['candidate_explanation']]}；{evidence}。")
    lines += ['', '## 分类与分割', '']
    for row in sorted(report['classification'], key=lambda item: -(item['FN']+item['FP']))[:3]:
        fn = ', '.join(f"{item['image_id']}({item['score']:.3f})" for item in row['false_negative_images'][:3]) or '无'
        fp = ', '.join(f"{item['image_id']}({item['score']:.3f})" for item in row['false_positive_images'][:3]) or '无'
        lines.append(f"- 分类{row['name']}：FN={row['FN']}、FP={row['FP']}；漏报ID(score)：{fn}；误报ID(score)：{fp}。")
    for row in sorted(report['segmentation'], key=lambda item: item['IoU'])[:3]:
        examples = ', '.join(f"{item['image_id']}(FN像素={item['FN_pixels']})" for item in row['largest_FN_pixel_examples'])
        lines.append(f"- 分割{row['name']}：IoU={row['IoU']:.4f}，欠分割FN/GT={row['undersegmentation_FN_per_GT']:.4f}，过分割FP/GT={row['oversegmentation_FP_per_GT']:.4f}；主要漏失样例：{examples}。")
    lines += ['', '所有逐类TP/FP/FN、分类计数和分割累计已与metrics.json断言一致。完整逐目标证据及所有类别统计见error_analysis.json。', '',
              '这里只能分析已保存的后处理候选。没有梯度、GPU推理、权重更新或测试集调参；观察不保证换损失或阈值会改善最终三任务表现。', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--split-file', type=Path, default=ROOT/'artifacts/split_manifest.json')
    parser.add_argument('--data-root', type=Path, default=ROOT/'data',
                        help='Read-only original train annotations for area provenance in older saved evaluations')
    args = parser.parse_args()
    output = args.evaluation/'error_analysis.json'
    if output.exists():
        raise FileExistsError(f'Previous diagnostic preserved: {output}')
    result = analyze(args.evaluation, args.split_file, args.data_root)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (args.evaluation/'error_analysis.md').write_text(markdown(result), encoding='utf-8')
    print(json.dumps({'evaluation': str(args.evaluation), 'detection': {
        key: result['detection'][key] for key in ('totals', 'FN_candidate_decomposition', 'native_area_bins')}}, ensure_ascii=False, indent=2))
