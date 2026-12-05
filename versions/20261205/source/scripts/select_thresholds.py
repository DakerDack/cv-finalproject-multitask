"""Choose export/display thresholds from saved validation predictions only."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.metrics import classification_ap,detection_ap50

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation',type=Path,required=True)
    args=p.parse_args();root=args.evaluation
    metrics=json.loads((root/'metrics.json').read_text(encoding='utf-8'))
    records=json.loads((root/'validation_predictions_and_truth.json').read_text(encoding='utf-8'))
    pr=json.loads((root/'detection_pr.json').read_text(encoding='utf-8'))
    assert len(records)==117
    ground={r['image_id']:{'boxes':r['gt_boxes'],'labels':r['gt_labels']} for r in records}
    predictions={r['image_id']:np.asarray(r['detections'],dtype=np.float32).reshape(-1,6) for r in records}
    floors=[]
    for floor in [.001,.01,.05]:
        filtered={iid:rows[rows[:,4]>=floor] for iid,rows in predictions.items()}
        ap,mean,_=detection_ap50(filtered,ground)
        floors.append({'threshold':floor,'map50':mean,'class_ap50':ap,'predictions':sum(map(len,filtered.values()))})
    assert abs(floors[0]['map50']-metrics['detection_map50'])<1e-4
    # Keep the highest tested floor that preserves AP within numerical tolerance.
    export=max((r for r in floors if r['map50']>=floors[0]['map50']-1e-5),key=lambda r:r['threshold'])
    scores=np.concatenate([np.asarray(c['PR']['scores']) for c in pr])
    correct=np.concatenate([np.asarray(c['PR']['correct']) for c in pr])
    count=sum(c['GT'] for c in pr);display=[]
    for threshold in np.arange(.05,.951,.05):
        keep=scores>=threshold;tp=int(correct[keep].sum());fp=int(keep.sum())-tp;fn=count-tp
        display.append({'threshold':round(float(threshold),2),'TP':tp,'FP':fp,'FN':fn,'F1':2*tp/(2*tp+fp+fn)})
    chosen=max(display,key=lambda r:r['F1'])
    rounded={}
    for iid,rows in predictions.items():
        rows=rows[rows[:,4]>=export['threshold']].copy();rows[:,4]=np.round(rows[:,4],3);rounded[iid]=rows
    _,rounded_det,_=detection_ap50(rounded,ground)
    _,rounded_cls=classification_ap([r['class_targets'] for r in records],np.round([r['class_scores'] for r in records],3))
    result={'checkpoint_sha256':metrics['checkpoint_sha256'],'validation_images':117,
            'export_threshold':export['threshold'],'display_threshold':chosen['threshold'],
            'export_floor_candidates':floors,'display_threshold_candidates':display,
            'display_selection':chosen,'three_decimal_classification_map':rounded_cls,
            'three_decimal_detection_map50':rounded_det,
            'rule':'Export: highest tested low floor within 1e-5 AP50 of .001. Display: maximum validation micro-F1 on .05 increments. AP ranking and display threshold have different uses.',
            'test_data_used':False,'hidden_test_score':'UNKNOWN'}
    (root/'threshold_selection.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['export_threshold','display_threshold','display_selection','three_decimal_classification_map','three_decimal_detection_map50']},indent=2))

if __name__=='__main__':main()
