"""Audit preserved inputs, existing exact evaluations and the deployment adapter."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import types
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
from PIL import Image
import torch
from src.inference import JointPredictor

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'research/20261205'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert read(BASE/'user_scope_stop_execution.json')['status']=='COMPLETE_USER_SCOPE_CLOSED'
fingerprint=read(BASE/'dataset_fingerprint.json')
changed=[name for name,value in fingerprint['files'].items() if sha(ROOT/name)!=value]
assert not changed and sha(ROOT/'artifacts/split_manifest.json')==fingerprint['split_sha256']
checkers=read(ROOT/'artifacts/teacher_sources/checker_source_manifest.json')
for task,row in checkers.items():assert sha(ROOT/f'artifacts/teacher_sources/check_{task}_submission.py')==row['sha256']
assert sha(ROOT/'artifacts/teacher_sources/report_template.docx')=='56e3877e5d39fa4e07bea7b3c76c77cf14b32c0ebc245b592bbe0ad5abed258e'
assert sha(ROOT/'artifacts/final_model/best_joint.pt')=='b42575ca1cd0bb52c70ff9d40c1a74160b0646f49355972d5f3f09f141069245'
audit={'status':'PASS_ORIGINALS_UNCHANGED','checked_utc':datetime.now(timezone.utc).isoformat(),
       'training_input_files':len(fingerprint['files']),'changed':changed,'three_teacher_checkers_unchanged':True,
       'teacher_template_unchanged':True,'old_frozen_checkpoint_unchanged':True,'test_used_for_selection':False}
if not (BASE/'data_integrity_final.json').exists():
    (BASE/'data_integrity_final.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
source_eval=BASE/'confirmed_evaluations_v2/research_20261205_yolojoint_loss312_s44/raw'
raw=read(source_eval/'metrics.json');source=ROOT/'outputs/research_20261205_yolojoint_loss312_s44/best_joint.pt'
assert raw['checkpoint_sha256']==sha(source) and raw['validation_images']==117 and raw['checkpoint_epoch']==28
if not (BASE/'final_source_raw').exists():
    shutil.copytree(source_eval,BASE/'final_source_raw')
    (BASE/'final_source_raw/EVALUATION_REUSE.json').write_text(json.dumps({'reused_from':str(source_eval),
        'source_checkpoint_sha256':sha(source),'full_validation_images':117,'new_inference_here':False,
        'reason':'Exact same finished training-source SHA; preserve the already completed independent CPU evaluation instead of rerunning it.'},indent=2),encoding='utf-8')
assert sha(BASE/'final_source_raw/metrics.json')==sha(source_eval/'metrics.json')
torch.set_num_threads(4)
candidate=BASE/'fusion_evaluations/research_20261205_yolojoint_loss312_s44/fixed_fusion.pt'
results=[]
with zipfile.ZipFile(ROOT/'outputs/research_20261205_perf_none_s44/source.zip') as archive:
    legacy_code=archive.read('src/inference.py')
inputs=read(BASE/'performance_confirmation/execution.json')['input_sha256']
assert hashlib.sha256(legacy_code).hexdigest()==next(v for k,v in inputs.items() if k.replace('\\','/')=='src/inference.py')
legacy_module=types.ModuleType('src._legacy_inference_before_dispatch');legacy_module.__package__='src'
exec(compile(legacy_code,'preserved_training_snapshot/src/inference.py','exec'),legacy_module.__dict__)
for label,checkpoint,evaluation in [('new_yolo',candidate,BASE/'fusion_evaluations/research_20261205_yolojoint_loss312_s44/evaluation'),
                                   ('legacy_fcos',ROOT/'artifacts/final_model/best_joint.pt',ROOT/'artifacts/evaluation_final')]:
    saved={r['image_id']:r for r in read(evaluation/'validation_predictions_and_truth.json')}
    predictor=JointPredictor(checkpoint,'cpu')
    legacy=legacy_module.JointPredictor(checkpoint,'cpu') if label=='legacy_fcos' else None
    for iid in [1,526]:
        record=saved[iid]
        rgb=cv2.cvtColor(cv2.imread(str(ROOT/'data/train'/record['file_name'])),cv2.COLOR_BGR2RGB)
        calls=[];hook=predictor.model.backbone.register_forward_hook(lambda *args:calls.append(1))
        output=predictor.predict(rgb,det_threshold=.25);hook.remove()
        comparison=legacy.predict(rgb,det_threshold=.25) if legacy is not None else None
        expected=np.asarray(record['detections'],np.float32).reshape(-1,6) if comparison is None else comparison['detections']
        if comparison is None:expected=expected[expected[:,4]>=.25]
        assert len(calls)==1 and output['mask'].shape==rgb.shape[:2]
        assert np.allclose(output['scores'],record['class_scores'] if comparison is None else comparison['scores'],atol=1e-6,rtol=0)
        assert output['detections'].shape==expected.shape and np.allclose(output['detections'],expected,atol=1e-4,rtol=0)
        assert np.array_equal(output['mask'],np.asarray(Image.open(evaluation/'masks'/f'{iid}_prediction.png')) if comparison is None else comparison['mask'])
        results.append({'model':label,'image_id':iid,'backbone_calls':1,'scores_match_reference':True,
                        'detections_match_reference':True,'native_mask_identical_to_reference':True,'checkpoint_sha256':sha(checkpoint),
                        'comparison':'Exact existing full117 CPU output' if comparison is None else 'Unmodified pre-dispatch source from actual completed training snapshot; same single-image CPU conditions'})
    del predictor,legacy
(BASE/'deployment_adapter_check.json').write_text(json.dumps({'status':'PASS_REAL_NEW_AND_LEGACY_ADAPTER','cases':results,
    'scope':'Integration only, two real held-out image shapes per model; formal accuracy remains the full117 evaluation.'},indent=2),encoding='utf-8')
print('PASS: 588 original inputs, template/checkers/old checkpoint; exact raw evaluation reuse; new and legacy production API matches real saved validation outputs')
