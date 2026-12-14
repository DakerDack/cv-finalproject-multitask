"""Measure actual JSON serialization effects on 117 validation outputs only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.data import read_annotations, rasterize_multilabel_native
from src.metrics import classification_ap, detection_ap50
from scripts.export_predictions import serialize_predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    metrics = json.loads((args.evaluation/'metrics.json').read_text(encoding='utf-8'))
    records = json.loads((args.evaluation/'validation_predictions_and_truth.json').read_text(encoding='utf-8'))
    split = json.loads(Path('artifacts/split_manifest.json').read_text(encoding='utf-8'))
    assert len(records) == 117 and {r['image_id'] for r in records} == set(split['val_ids'])
    assert metrics['test_data_used'] in [False, 0]
    args.output.mkdir(parents=True, exist_ok=False)
    serialized = {task: [] for task in ['classification','detection','segmentation']}
    raw_detections = {}; gt = {}; labels = []
    for record in records:
        iid = record['image_id']; labels.append(record['class_targets'])
        serialized['classification'].append({'image_id':iid,'scores':record['class_scores']})
        raw_detections[iid] = np.asarray(record['detections'],np.float32).reshape(-1,6)
        gt[iid] = {'boxes':record['gt_boxes'],'labels':record['gt_labels']}
        # Same float32 XYXY -> XYWH arithmetic and formatter as the test exporter.
        for x0,y0,x1,y1,score,cls in raw_detections[iid]:
            serialized['detection'].append({'image_id':iid,'category_id':int(cls)+1,
                'bbox':[float(x0),float(y0),float(x1-x0),float(y1-y0)],'score':float(score)})
        serialized['segmentation'].extend({'image_id':iid,**region} for region in record['segmentation_polygons'])
    parsed = {}; files = {}
    for task, rows in serialized.items():
        text = serialize_predictions(rows,task)
        path = args.output/f'validation_{task}.json'; path.write_text(text,encoding='utf-8')
        parsed[task] = json.loads(text)
        files[task] = {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'records':len(rows)}
    image_order = [r['image_id'] for r in records]
    scores = {r['image_id']:r['scores'] for r in parsed['classification']}
    class_ap, class_mean = classification_ap(labels,[scores[i] for i in image_order])
    _, native_class = classification_ap(labels,[r['class_scores'] for r in records])
    decoded = {i:[] for i in image_order}
    for row in parsed['detection']:
        x,y,w,h = row['bbox']
        decoded[row['image_id']].append([x,y,x+w,y+h,row['score'],row['category_id']-1])
    det_ap, det_mean, _ = detection_ap50(decoded,gt)
    _, native_detection, _ = detection_ap50(raw_detections,gt)
    assert abs(native_class-metrics['classification_map'])<1e-8
    assert abs(native_detection-metrics['detection_map50'])<1e-8
    annotations, images = read_annotations('data','train')
    regions = {i:[] for i in image_order}; truth = {i:[] for i in image_order}
    for row in parsed['segmentation']:
        regions[row['image_id']].append(row)
    for row in annotations['segmentation']['annotations']:
        if row['image_id'] in truth:
            truth[row['image_id']].append(row)
    # SegmentationConfusion consumes an exclusive label map. Serialized polygons
    # retain class masks independently, so accumulate explicit foreground TP/FP/FN.
    tp=np.zeros(10,np.int64); fp=tp.copy(); fn=tp.copy()
    for iid in image_order:
        prediction = rasterize_multilabel_native(images[iid],regions[iid])
        target = rasterize_multilabel_native(images[iid],truth[iid])
        tp += (prediction & target).sum(axis=(1,2))
        fp += (prediction & ~target).sum(axis=(1,2))
        fn += (~prediction & target).sum(axis=(1,2))
    iou = np.divide(tp,tp+fp+fn,out=np.full(10,np.nan),where=(tp+fp+fn)>0)
    polygon_mean = float(np.nanmean(iou))
    assert abs(polygon_mean-metrics['polygon_export']['miou_against_GT'])<1e-10
    result = {'status':'PASS_FULL_VALIDATION_JSON_ROUNDTRIP','checkpoint_sha256':metrics['checkpoint_sha256'],
              'validation_images':117,'test_data_used':False,'official_checkers_run':False,
              'official_checker_note':'These are 117 real validation predictions, not the official 65-image submission. Schema serialization is reused; hidden format checks occur separately after freezing.',
              'native':{k:metrics[k] for k in ['classification_map','detection_map50','segmentation_miou']},
              'serialized':{'classification_map':class_mean,'detection_map50':det_mean,'segmentation_miou':polygon_mean},
              'per_class':{'classification_AP':class_ap,'detection_AP50':det_ap,'segmentation_IoU':iou.tolist()},'files':files,
              'limits':'Uses the same local metric implementation and deterministic record order. Rounded detection ties depend on this ordering; hidden evaluator tie handling is unknown. No setting selected here.'}
    result['serialized_minus_native']={k:result['serialized'][k]-result['native'][k] for k in result['native']}
    (args.output/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k in ['status','native','serialized','serialized_minus_native']}))


if __name__=='__main__':
    main()
