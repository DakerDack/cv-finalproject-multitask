"""Independent, full fixed-validation evaluation of one joint checkpoint.

Never reads the course test split. All reported masks/boxes use native pixels.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data import (CLASS_NAMES, UnifiedDataset, collate,
                      rasterize_multilabel_native, rasterize_native, restore_mask,native_detection_target)
from src.metrics import (SegmentationConfusion, average_precision_101, box_iou_np,
                         classification_ap, decode_detections, detection_ap50)
from src.model import UnifiedMultiTaskNet

COLORS = np.array([[0, 0, 0], [230, 80, 70], [60, 155, 220], [230, 165, 45],
                   [100, 180, 90], [170, 110, 220], [30, 185, 175],
                   [240, 125, 185], [160, 150, 70], [110, 135, 220],
                   [220, 115, 50]], dtype=np.uint8)


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def write_json(path, value):
    path.write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def ratio(a, b):
    return float(a / b) if b else None


def binary_metrics(tp, fp, fn, tn=None):
    result = {'TP': int(tp), 'FP': int(fp), 'FN': int(fn),
              'precision': ratio(tp, tp+fp), 'recall': ratio(tp, tp+fn),
              'F1': ratio(2*tp, 2*tp+fp+fn)}
    if tn is not None:
        result.update(TN=int(tn), sensitivity=ratio(tp, tp+fn),
                      specificity=ratio(tn, tn+fp), accuracy=ratio(tp+tn, tp+fp+fn+tn))
    return result


def detection_details(predictions, ground_truth, threshold=.25):
    """Independent greedy matcher plus raw PR points; cross-checked against AP API."""
    classes = []
    per_image = {iid: {'TP': 0, 'FP': 0, 'FN': len(gt['boxes'])}
                 for iid, gt in ground_truth.items()}
    for c, name in enumerate(CLASS_NAMES):
        truth = {iid: np.asarray(gt['boxes'])[np.asarray(gt['labels']) == c]
                 for iid, gt in ground_truth.items()}
        n_gt = sum(map(len, truth.values()))
        seen = {iid: np.zeros(len(boxes), bool) for iid, boxes in truth.items()}
        ranked = sorted([(float(p[4]), iid, p[:4]) for iid, pp in predictions.items()
                         for p in pp if int(p[5]) == c], key=lambda p: -p[0])
        scores, correct = [], []
        for score, iid, box in ranked:
            boxes = truth.get(iid, np.zeros((0, 4)))
            match = False
            if len(boxes):
                iou = box_iou_np(np.asarray(box)[None], boxes)[0]
                iou[seen[iid]] = -1
                j = int(iou.argmax())
                if iou[j] >= .5:
                    seen[iid][j] = True
                    match = True
            scores.append(score)
            correct.append(int(match))
            if score >= threshold:
                per_image[iid]['TP' if match else 'FP'] += 1
                per_image[iid]['FN'] -= int(match)
        scores_array = np.asarray(scores)
        correct_array = np.asarray(correct, dtype=np.int64)
        keep = scores_array >= threshold
        tp = int(correct_array[keep].sum())
        fp = int(keep.sum()) - tp
        tp_curve = np.cumsum(correct_array)
        precision = tp_curve / np.maximum(1, np.arange(len(correct_array)) + 1)
        recall = tp_curve / n_gt if n_gt else np.full(len(tp_curve), np.nan)
        classes.append({'category_id': c+1, 'name': name, 'GT': n_gt,
                        'AP50': average_precision_101(scores, correct, n_gt),
                        **binary_metrics(tp, fp, n_gt-tp),
                        'PR': {'scores': scores, 'correct': correct,
                               'precision': precision, 'recall': recall}})
    return classes, per_image


def plots(out, classification, detection, segmentation, y, probability, checkpoint):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for c, name in enumerate(CLASS_NAMES):
        order = np.argsort(-probability[:, c], kind='stable')
        scores = probability[order, c]
        boundaries = np.r_[np.where(np.diff(scores) != 0)[0], len(scores)-1]
        tp = np.cumsum(y[order, c])[boundaries]
        recall = tp / max(1, y[:, c].sum())
        precision = tp / (boundaries+1)
        color = COLORS[c+1] / 255
        axes[0].step(np.r_[0, recall], np.r_[1, precision], where='post', color=color, label=name)
        pr = detection[c]['PR']
        axes[1].step(pr['recall'], pr['precision'], where='post', color=color, label=name)
    for ax, title in zip(axes, ['Classification precision-recall', 'Detection PR at IoU 0.5']):
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='Recall', ylabel='Precision', title=title)
        ax.title.set_fontsize(14)
        ax.xaxis.label.set_fontsize(14)
        ax.yaxis.label.set_fontsize(14)
        ax.tick_params(labelsize=12)
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=10.5, loc='lower left', ncol=2)
    fig.tight_layout()
    fig.savefig(out/'precision_recall.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(10)
    for offset, values, label in [(-.25, [c['AP'] for c in classification], 'Classification AP'),
                                  (0, [c['AP50'] for c in detection], 'Detection AP50'),
                                  (.25, [c['IoU'] for c in segmentation], 'Segmentation IoU')]:
        ax.bar(x+offset, values, .25, label=label)
    ax.set_xticks(x, CLASS_NAMES, rotation=30, ha='right', fontsize=14)
    ax.set(ylim=(0, 1.02), ylabel='Validation score', title='One joint checkpoint, same held-out images')
    ax.title.set_fontsize(15)
    ax.yaxis.label.set_fontsize(15)
    ax.tick_params(axis='y', labelsize=13)
    ax.legend(fontsize=14)
    fig.tight_layout()
    fig.savefig(out/'metrics_by_class.png', dpi=180)
    plt.close(fig)
    history = checkpoint.parent/'history.csv'
    if not history.exists():
        return
    with history.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    epochs = [int(row['epoch']) for row in rows]
    groups = [(['train_loss', 'val_loss'], 'Joint loss'),
              (['train_classification', 'train_detection', 'train_segmentation'], 'Training task losses'),
              (['val_classification', 'val_detection', 'val_segmentation'], 'Validation task losses'),
              (['val_cls_mAP', 'val_det_mAP50', 'val_seg_mIoU'], 'Validation task metrics')]
    for ax, (keys, title) in zip(axes.flat, groups):
        for key in keys:
            if key in rows[0]:
                ax.plot(epochs, [float(row[key]) for row in rows], label=key)
        ax.set(title=title, xlabel='Epoch')
        ax.title.set_fontsize(14)
        ax.xaxis.label.set_fontsize(14)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=11)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/'training_curves.png', dpi=180)
    plt.close(fig)


def sample_figure(out, role, record, info, seg_annotations, root):
    image = cv2.cvtColor(cv2.imread(str(root/'train'/info['file_name'])), cv2.COLOR_BGR2RGB)
    gt_mask = rasterize_native(info, seg_annotations)
    pred_mask = cv2.imread(str(out/'masks'/f"{record['image_id']}_prediction.png"), cv2.IMREAD_GRAYSCALE)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    titles = ['Original + class GT', 'Original + class prediction',
              'Detection GT', 'Detection score >= 0.25', 'Segmentation GT', 'Segmentation prediction']
    for ax, title in zip(axes.flat, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=14)
        ax.axis('off')
    gt_classes = [CLASS_NAMES[c] for c, v in enumerate(record['class_targets']) if v]
    pred_classes = [f'{CLASS_NAMES[c]} {v:.3f}' for c, v in enumerate(record['class_scores']) if v >= .5]
    axes[0, 0].text(.02, .98, '\n'.join(gt_classes) or 'No foreground', va='top', transform=axes[0, 0].transAxes,
                    fontsize=14, color='white', bbox={'facecolor': 'black', 'alpha': .7})
    axes[0, 1].text(.02, .98, '\n'.join(pred_classes) or 'No score >= 0.5', va='top', transform=axes[0, 1].transAxes,
                    fontsize=14, color='white', bbox={'facecolor': 'black', 'alpha': .7})
    dense=max(len(record['gt_boxes']),sum(p[4]>=.25 for p in record['detections']))>20
    labelled_gt=set();labelled_pred=set()
    for box, label in zip(record['gt_boxes'], record['gt_labels']):
        x, y, x1, y1 = box
        axes[0, 2].add_patch(Rectangle((x, y), x1-x, y1-y, fill=False, linewidth=1.5, color=COLORS[label+1]/255))
        if not dense or label not in labelled_gt:
            axes[0, 2].text(x, y, str(label+1), fontsize=12, color='white', backgroundcolor='black')
            labelled_gt.add(label)
    # Fourth panel is lower left in this compact 2x3 layout.
    for p in record['detections']:
        x, y, x1, y1, score, label = p
        if score < .25:
            continue
        axes[1, 0].add_patch(Rectangle((x, y), x1-x, y1-y, fill=False, linewidth=1.5, color=COLORS[int(label)+1]/255))
        if not dense or int(label) not in labelled_pred:
            axes[1, 0].text(x, y, f'{int(label)+1}:{score:.2f}', fontsize=12, color='white', backgroundcolor='black')
            labelled_pred.add(int(label))
    for ax, mask in [(axes[1, 1], gt_mask), (axes[1, 2], pred_mask)]:
        rgba = np.dstack([COLORS[mask]/255, (mask > 0)*.55])
        ax.imshow(rgba)
    legend = '\n'.join(' | '.join(f'{c+1}={CLASS_NAMES[c]}' for c in range(start, start+5))
                       for start in (0, 5))
    fig.suptitle(f"Validation image_id={record['image_id']} | selected {role} example", fontsize=16)
    fig.text(.5, .015, legend, ha='center', fontsize=12, linespacing=1.2)
    if dense:
        fig.text(.5,.071,'Dense scene: all boxes shown; one text label per class. Full box scores are retained in JSON.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0, .09, 1, .94))
    fig.savefig(out/f"example_{role}_{record['image_id']}.png", dpi=150)
    plt.close(fig)


@torch.inference_mode()
def evaluate(args):
    from src.inference import mask_to_polygons
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'masks').mkdir()
    (out/'gt_masks').mkdir()
    torch.set_num_threads(args.torch_threads)
    device = torch.device('cuda:0' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    split = json.loads(args.split_file.read_text(encoding='utf-8-sig'))
    split_hash = hashlib.sha256(args.split_file.read_bytes()).hexdigest()
    if config.get('split_sha256'):
        assert config['split_sha256'] == split_hash, 'Checkpoint uses a different split manifest'
    assert set(split['train_ids']).isdisjoint(split['val_ids']), 'Train/validation ID leakage'
    assert len(split['val_ids']) == len(set(split['val_ids'])) == 117, 'Full fixed 117-image validation required'
    dataset = UnifiedDataset(args.data_root, 'train', split['val_ids'], imgsz=config['imgsz'])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    net = UnifiedMultiTaskNet(pretrained=False, fpn_channels=config.get('fpn_channels', 96),
                             detector=config.get('detector', 'center')).to(device)
    net.load_state_dict(checkpoint['model'])
    net.eval()
    backbone_calls = [0]
    def count_forward(module, inputs, outputs):
        backbone_calls[0] += 1
    handle = net.backbone.register_forward_hook(count_forward)
    predictions, ground_truth, records = {}, {}, []
    labels, probabilities = [], []
    segmentation = SegmentationConfusion()
    poly_tp = np.zeros(10, np.int64)
    poly_pred = np.zeros(10, np.int64)
    poly_gt = np.zeros(10, np.int64)
    roundtrip_intersection = np.zeros(10, np.int64)
    roundtrip_union = np.zeros(10, np.int64)
    changed_pixels = 0
    forward_seconds = 0.
    tic = time.perf_counter()
    for batch in loader:
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        forward_start = time.perf_counter()
        result = net(batch['images'].to(device))  # exactly one shared forward per batch
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        forward_seconds += time.perf_counter()-forward_start
        class_logits=result['classification'].cpu().numpy()
        class_scores = (result['classification']/float(config.get('classification_temperature',1.0))).sigmoid().cpu().numpy()
        metas = [t['metadata'] for t in batch['targets']]
        decoded = decode_detections(result['detection'], metas, threshold=.001, iou=.6)
        masks = result['segmentation'].argmax(1).cpu().numpy().astype(np.uint8)
        for i, target in enumerate(batch['targets']):
            iid = int(target['image_id'])
            truth = rasterize_multilabel_native(dataset.images[iid], dataset.regions[iid])
            native = restore_mask(masks[i], metas[i])
            segmentation.add(native, truth)
            regions = mask_to_polygons(native)
            refill = rasterize_multilabel_native(dataset.images[iid], regions)
            poly_tp += (refill & truth).sum((1, 2))
            poly_pred += refill.sum((1, 2))
            poly_gt += truth.sum((1, 2))
            for c in range(10):
                native_c = native == c+1
                roundtrip_intersection[c] += (refill[c] & native_c).sum()
                roundtrip_union[c] += (refill[c] | native_c).sum()
                changed_pixels += int((refill[c] != native_c).sum())
            cv2.imwrite(str(out/'masks'/f'{iid}_prediction.png'), native)
            np.savez_compressed(out/'gt_masks'/f'{iid}.npz', foreground=truth)
            predictions[iid] = decoded[i]
            ground_truth[iid] = native_detection_target(dataset.boxes[iid])
            y = batch['class_targets'][i].numpy()
            labels.append(y)
            probabilities.append(class_scores[i])
            image_seg = SegmentationConfusion()
            image_seg.add(native, truth)
            positive = class_scores[i] >= .5
            cls = binary_metrics(int((positive & (y == 1)).sum()), int((positive & (y == 0)).sum()),
                                 int((~positive & (y == 1)).sum()))
            records.append({'image_id': iid, 'file_name': dataset.images[iid]['file_name'],
                            'class_targets': y, 'class_scores': class_scores[i],
                            'classification_logits':class_logits[i],
                            'classification_at_0.5': cls,
                            'gt_boxes': ground_truth[iid]['boxes'], 'gt_labels': ground_truth[iid]['labels'],
                            'gt_native_bbox_areas':[float(a['bbox'][2])*float(a['bbox'][3]) for a in dataset.boxes[iid]],
                            'detections': decoded[i], 'segmentation': image_seg.report(),
                            'segmentation_polygons': regions})
        print(f'Validated {len(records)}/117 images', flush=True)
    handle.remove()
    assert backbone_calls[0] == len(loader), 'Expected one backbone call per batch'
    y, probability = np.asarray(labels), np.asarray(probabilities)
    class_ap, class_map = classification_ap(y, probability)
    det_ap, det_map, n_gt = detection_ap50(predictions, ground_truth)
    detection, per_image_det = detection_details(predictions, ground_truth)
    assert np.allclose(det_ap, [c['AP50'] for c in detection], equal_nan=True), 'Independent AP matcher disagrees'
    classification = []
    for c, name in enumerate(CLASS_NAMES):
        pred, gt = probability[:, c] >= .5, y[:, c] == 1
        classification.append({'category_id': c+1, 'name': name, 'AP': class_ap[c],
                               **binary_metrics((pred & gt).sum(), (pred & ~gt).sum(),
                                                (~pred & gt).sum(), (~pred & ~gt).sum())})
    seg_report = segmentation.report()
    seg_classes = []
    for c, name in enumerate(CLASS_NAMES):
        tp, fp, fn = (seg_report[k][c] for k in ('class_tp', 'class_fp', 'class_fn'))
        seg_classes.append({'category_id': c+1, 'name': name, 'GT_pixels': seg_report['gt_pixels'][c],
                            'IoU': seg_report['class_iou'][c], 'Dice': ratio(2*tp, 2*tp+fp+fn),
                            **binary_metrics(tp, fp, fn)})
    poly_union = poly_pred + poly_gt - poly_tp
    poly_iou = np.divide(poly_tp, poly_union, out=np.full(10, np.nan), where=poly_union > 0)
    roundtrip_iou = np.divide(roundtrip_intersection, roundtrip_union,
                             out=np.full(10, np.nan), where=roundtrip_union > 0)
    for record in records:
        d = per_image_det[record['image_id']]
        record['detection_at_0.25'] = binary_metrics(d['TP'], d['FP'], d['FN'])
        # This score only chooses illustrative examples; it never selects checkpoints.
        record['illustration_selection_score'] = np.mean([
            record['classification_at_0.5']['F1'] or 0,
            record['detection_at_0.25']['F1'] or 0, record['segmentation']['miou']])
    ordered = sorted(records, key=lambda r: r['illustration_selection_score'])
    examples = {'success': ordered[-1], 'failure': ordered[0]}
    used = {r['image_id'] for r in examples.values()}
    examples['complex'] = max([r for r in records if r['image_id'] not in used], key=lambda r: len(r['gt_boxes']))
    for role, record in examples.items():
        iid = record['image_id']
        sample_figure(out, role, record, dataset.images[iid], dataset.regions[iid], args.data_root)
    summary = {
        'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'checkpoint_epoch': checkpoint.get('best_epoch', checkpoint.get('epoch')),
        'config': config, 'split_sha256': split_hash,
        'validation_images': len(records), 'device': str(device), 'backbone_forward_calls': backbone_calls[0],
        'test_data_used': False,
        'evaluation_seconds': time.perf_counter()-tic, 'forward_seconds_including_device_copy': forward_seconds,
        'classification_map': class_map, 'detection_map50': det_map,
        'segmentation_miou': seg_report['miou'],
        'classification': classification, 'detection': [{k: v for k, v in c.items() if k != 'PR'} for c in detection],
        'segmentation': seg_classes,
        'segmentation_valid_classes': seg_report['valid_foreground_classes'],
        'polygon_export': {'class_IoU_against_GT': poly_iou, 'miou_against_GT': np.nanmean(poly_iou),
                           'miou_change_from_native_mask': np.nanmean(poly_iou)-seg_report['miou'],
                           'class_roundtrip_IoU': roundtrip_iou, 'mean_roundtrip_IoU': np.nanmean(roundtrip_iou),
                           'changed_class_pixel_memberships': changed_pixels},
        'definitions': {'classification': '10-class macro step-integrated AP, tied-score groups; supplementary threshold .5',
                        'detection': 'IoU >= .5; score descending same-image/class unmatched GT; 101 recall-point AP; confidence floor .001; NMS .6; max_det 300; top_k 500 per level; supplementary threshold .25',
                        'segmentation': 'native-resolution class-union GT, global pixel TP/FP/FN; foreground classes with nonzero union; background excluded; zero denominator=null',
                        'sample_selection': 'Illustrations only: mean(image classification F1, detection F1, foreground mIoU); max/min, plus remaining max GT count; this is not a model selection score',
                        'hidden_test': 'Not read, predicted, scored or used for tuning by this script'},
        'examples': {role: {'image_id': r['image_id'], 'classification': r['classification_at_0.5'],
                             'detection': r['detection_at_0.25'], 'segmentation': r['segmentation']}
                     for role, r in examples.items()}}
    write_json(out/'metrics.json', summary)
    write_json(out/'validation_predictions_and_truth.json', records)
    write_json(out/'detection_pr.json', detection)
    plots(out, classification, detection, seg_classes, y, probability, args.checkpoint)
    lines = ['# 真实验证图像样例与错误统计', '',
             '三个样例来自同一固定验证集、单一联合权重的一次前向输出。选择排序只用于展示，不用于模型选择。', '']
    for role, r in examples.items():
        missed = [CLASS_NAMES[c] for c in range(10) if r['class_targets'][c] and r['class_scores'][c] < .5]
        false = [CLASS_NAMES[c] for c in range(10) if not r['class_targets'][c] and r['class_scores'][c] >= .5]
        d = r['detection_at_0.25']
        lines += [f"## {role}: image_id={r['image_id']}", '',
                  f"分类阈值0.5：漏报={missed}；误报={false}。",
                  f"检测阈值0.25、IoU0.5：GT={len(r['gt_boxes'])}，TP={d['TP']}，FP={d['FP']}，FN={d['FN']}。",
                  f"该图前景mIoU={r['segmentation']['miou']:.6f}（仅用于样例分析，总体指标采用全验证集像素累计）。", '',
                  '漏检可能涉及目标尺寸、置信度或定位误差；分割错误可能涉及边界或类别混淆。这些是待检验假设，不能仅凭样例认定因果。', '']
    (out/'examples.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ['validation_images', 'classification_map', 'detection_map50', 'segmentation_miou']}, indent=2))
    print('Evaluation evidence:', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--split-file', type=Path, default=Path('artifacts/split_manifest.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--torch-threads', type=int, default=4)
    evaluate(parser.parse_args())
