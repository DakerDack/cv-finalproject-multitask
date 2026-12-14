"""Versioned research delivery, authentic checks, user-cancelled PPT explicit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.package_delivery import FIXED_SOURCE_FILES, copy_material, run_logged
from scripts.export_predictions import official_checkers

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'research/20261205'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def source_paths():
    paths=[ROOT/name for name in FIXED_SOURCE_FILES]
    paths.append(ROOT/'README_RESEARCH_20261205.md')
    paths += [ROOT/name for name in ['AGENTS.md','CODEX_MASTER_TASK.md','progress.md','teacher_rubric_checklist.md','实测检查结果.md']]
    for directory in ['src','scripts','tests']:
        paths+=list((ROOT/directory).glob('*.py'))
    for pattern in ['*.py','*.md','*plan.json']:
        paths+=list(BASE.glob(pattern))
    paths += [BASE/name for name in ['segmentation_training_frequency.json','software_source.json','user_scope_stop_execution.json']]
    paths += [p for p in (BASE/'references_v2').iterdir() if p.is_file()]
    paths += [p for p in (ROOT/'artifacts/initialization/20261205_yolo_course').iterdir()
              if p.is_file() and p.suffix.lower() in ['.json','.yaml','.csv','.md']]
    paths=sorted(set(paths))
    assert all(p.is_file() and p.resolve().is_relative_to(ROOT) for p in paths)
    assert not any(p.suffix in ['.pt','.pth','.onnx','.pyc'] for p in paths)
    assert not any(part in {'data','.venv','.vendor','outputs','weights','__pycache__'} for p in paths for part in p.relative_to(ROOT).parts)
    return paths


def reproduce_source(source_zip,weight,freeze,destination,args):
    destination.mkdir(parents=True,exist_ok=False)
    project=destination/'source';project.mkdir()
    with zipfile.ZipFile(source_zip) as archive:
        assert all((project/name).resolve().is_relative_to(project.resolve()) for name in archive.namelist())
        archive.extractall(project)
    (destination/'weights').mkdir();copied=destination/'weights/best_joint.pt';shutil.copyfile(weight,copied)
    assert sha(copied)==freeze['sha256']
    env=os.environ.copy();env['PYTHONPATH']=str(args.dependency_root.resolve());env['PYTHONIOENCODING']='utf-8'
    checks={'scope':'Fresh source and real single-image model inference; existing dependencies reused. No browser, HTTP demo, screenshots or recording.',
            'checkpoint_sha256':sha(copied),'platform_demonstration':'SKIPPED_BY_USER'}
    for script in ['scripts/train_yolo_joint.py','scripts/evaluate_yolo_joint.py','scripts/export_predictions.py','app.py']:
        checks[Path(script).stem+'_help']=run_logged([sys.executable,script,'--help'],project,env,destination/(Path(script).stem+'_help.log'))
    split=json.loads((project/'artifacts/split_manifest.json').read_text(encoding='utf-8'));iid=split['val_ids'][0]
    images=json.loads((args.data_root/'train/annotations_classification.json').read_text(encoding='utf-8'))['images']
    info=next(row for row in images if row['id']==iid);image=(args.data_root/'train'/info['file_name']).resolve()
    code=('import sys,json;from pathlib import Path;import numpy as np;import torch;from PIL import Image;import src;'
          'from src.inference import JointPredictor;assert Path(src.__file__).resolve().is_relative_to(Path.cwd().resolve());'
          'torch.set_num_threads(4);p=JointPredictor(sys.argv[1],"cpu");calls=[];'
          'h=p.model.backbone.register_forward_hook(lambda *x:calls.append(1));'
          'image=np.asarray(Image.open(sys.argv[2]).convert("RGB"));r=p.predict(image);h.remove();'
          'assert len(calls)==1 and len(r["scores"])==10 and np.isfinite(r["scores"]).all();'
          'assert r["mask"].shape==image.shape[:2];'
          'print(json.dumps({"source_module":src.__file__,"backbone_calls":len(calls),'
          '"scores":r["scores"].tolist(),"detections":len(r["detections"]),"mask_shape":list(r["mask"].shape),'
          '"torch":torch.__version__,"numpy":np.__version__,"note":"Packaging inference contract only; not a new accuracy estimate"}))')
    checks['real_validation_inference']=run_logged([sys.executable,'-c',code,'../weights/best_joint.pt',str(image)],project,env,destination/'real_validation_inference.log')
    checks['validation_image_id']=iid
    checks['status']='PASS' if all(row['status']=='PASS' for row in checks.values() if isinstance(row,dict) and 'status' in row) else 'PARTIAL'
    (destination/'reproduction_manifest.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    return checks


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check-structure',action='store_true')
    p.add_argument('--freeze',type=Path)
    p.add_argument('--report-docx',type=Path)
    p.add_argument('--report-pdf',type=Path)
    p.add_argument('--predictions',type=Path)
    p.add_argument('--evaluation',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--dependency-root',type=Path,default=ROOT/'.vendor')
    args=p.parse_args()
    paths=source_paths()
    if args.check_structure:
        print(json.dumps({'status':'PASS_SOURCE_WHITELIST_ONLY','members':len(paths),'no_dataset_or_weights':True,'no_package_created':True}));return
    assert all(getattr(args,name) is not None for name in ['freeze','report_docx','report_pdf','predictions','evaluation','output'])
    freeze=json.loads(args.freeze.read_text(encoding='utf-8'))
    assert sha(freeze['checkpoint'])==freeze['sha256']
    assert json.loads((BASE/'user_scope_stop_execution.json').read_text(encoding='utf-8'))['status']=='COMPLETE_USER_SCOPE_CLOSED'
    args.output.mkdir(parents=True,exist_ok=False)
    package=args.output
    (package/'weights').mkdir();weight=package/'weights/best_joint.pt'
    shutil.copyfile(freeze['checkpoint'],weight);assert sha(weight)==freeze['sha256']
    initializer=ROOT/'artifacts/initialization/20261205_yolo_course/yolo11s_course_80ep.pt'
    assert sha(initializer)=='6cf862037ebce9c9c8f62dcfb1889c63d62590b1f680c9e34a20a032a73a2549'
    shutil.copyfile(initializer,package/'weights/yolo11s_course_80ep.pt')
    source_zip=package/'源码.zip'
    portable={**freeze,'checkpoint':'../weights/best_joint.pt','source_freeze_sha256':sha(args.freeze),
              'path_note':'Run from the freshly unpacked source directory; weights are supplied beside it.'}
    with zipfile.ZipFile(source_zip,'x',zipfile.ZIP_DEFLATED) as archive:
        for path in paths:archive.write(path,path.relative_to(ROOT).as_posix())
        archive.writestr('artifacts/final_model.json',json.dumps(portable,ensure_ascii=False,indent=2))
        archive.writestr('PACKAGE_PATHS.md','# 本包运行路径\n\n在本源码解压目录中运行：\n\n```powershell\npython app.py --checkpoint ../weights/best_joint.pt\n```\n\n最终权重SHA256：'+freeze['sha256']+'\n\n源码不含数据集/权重/虚拟环境。数据使用同一教师原始数据，模型与研究证据另附。PPT由用户取消，旧PPT不是本轮汇报。\n')
    with zipfile.ZipFile(source_zip) as archive:
        names=archive.namelist();assert len(names)==len(set(names))
        assert not any(n.lower().endswith(('.pt','.pth','.pyc','.onnx')) for n in names)
    materials={}
    for key,source,name,kind in [('word',args.report_docx,'项目设计报告_资料待确认.docx','docx'),
        ('pdf',args.report_pdf,'项目设计报告_资料待确认.pdf','pdf')]:
        materials[key]=copy_material(source,package/name,kind)
        assert materials[key]['status']=='PASS_CONTAINER'
    materials['video']={'status':'SKIPPED_BY_USER','no_new_demo_or_screenshots':True}
    exported=json.loads((args.predictions/'export_manifest.json').read_text(encoding='utf-8'))
    assert exported['checkpoint_sha256']==freeze['sha256'] and exported['coverage']['processed']==65
    prediction_dir=package/'predictions';prediction_dir.mkdir();copied={}
    for task in ['classification','detection','segmentation']:
        matches=list(args.predictions.glob(f'*{task}_predictions.json'));assert len(matches)==1
        target=prediction_dir/matches[0].name;shutil.copyfile(matches[0],target)
        assert sha(target)==exported['files'][task]['sha256'];copied[task]=target
    shutil.copyfile(args.predictions/'export_manifest.json',prediction_dir/'export_manifest.json')
    reproduction_root=ROOT/'artifacts/reproductions'/package.name
    reproduced=reproduce_source(source_zip,weight,freeze,reproduction_root,args)
    assert reproduced['status']=='PASS'
    check_root=reproduction_root/'copied_prediction_checks';check_root.mkdir()
    checks=official_checkers(copied,ROOT/'artifacts/teacher_sources',check_root,False)
    assert len(checks)==3 and all(row['status']=='PASS' for row in checks.values())
    evidence=package/'evidence';evidence.mkdir()
    report_qa=json.loads((args.report_docx.parent/'report_qa.json').read_text(encoding='utf-8'))
    assert report_qa['docx_sha256']==sha(args.report_docx) and report_qa['pdf_sha256']==sha(args.report_pdf)
    assert report_qa['pages']==24 and report_qa['core_metrics_and_frozen_sha_match'] is True
    shutil.copyfile(args.report_docx.parent/'report_qa.json',evidence/'report_qa.json')
    shutil.copytree(args.report_docx.parent/'rendered_110dpi',evidence/'report_rendered_pages')
    shutil.copytree(args.evaluation,evidence/'final_evaluation')
    for source in [args.freeze,BASE/'final_vs_old_bootstrap.json',BASE/'user_scope_stop_execution.json',
                   BASE/'final_validation_audit.json',BASE/'data_integrity_final.json',
                   BASE/'deployment_adapter_check.json',BASE/'platform_demo_user_cancelled.json',
                   ROOT/'delivery/FINAL_AUDIT.md',reproduction_root/'reproduction_manifest.json',
                   reproduction_root/'real_validation_inference.log',
                   *check_root.glob('official_*_checker.log')]:
        shutil.copyfile(source,evidence/source.name)
    for directory in ['loss_results','yolo_results','performance_results','main_frontier_review']:
        shutil.copytree(BASE/directory,evidence/directory)
    for directory in ['confirmed_evaluations_v2','confirmed_last_evaluations_v2']:
        (evidence/directory).mkdir()
        shutil.copyfile(BASE/directory/'execution.json',evidence/directory/'execution.json')
        for source in (BASE/directory).glob('*/metrics.json'):
            target=evidence/directory/source.parent.name;target.mkdir()
            shutil.copyfile(source,target/'metrics.json')
    for directory in ['photometric_gate_v2','segmentation_balance_gate','optional_evaluations','final_frontier_queue']:
        (evidence/directory).mkdir()
        shutil.copyfile(BASE/directory/'execution.json',evidence/directory/'execution.json')
    for source in [Path(freeze['selection_evidence']),Path(freeze['identity_evidence'])]:
        shutil.copyfile(source,evidence/source.name)
    for source in [args.evaluation/'submission_roundtrip/audit.json',args.evaluation/'paper_examples/manifest.json']:
        shutil.copyfile(source,evidence/(source.parent.name+'_'+source.name))
    for study in ['loss_ablation','performance_exploration','performance_confirmation','yolo_exploration','yolo_confirmation']:
        receipt=json.loads((BASE/study/'execution.json').read_text(encoding='utf-8'))
        for row in receipt['results']:
            folder=ROOT/'outputs'/row['run_name'];target=evidence/'training'/row['run_name'];target.mkdir(parents=True)
            for name in ['config.json','history.csv','best_metrics.json','source.zip','pip_freeze.txt','shared_update_verified.json','metrics_by_epoch.jsonl']:
                if (folder/name).is_file():shutil.copyfile(folder/name,target/name)
    manifest={'status':'PARTIAL_IDENTITY_PENDING_PPT_DEMO_USER_SKIPPED','checkpoint_sha256':freeze['sha256'],
              'source_zip_sha256':sha(source_zip),'source_members':names,'materials':materials,
              'presentation':'SKIPPED_BY_USER; historical deck preserved outside this new package',
              'platform_demonstration':'SKIPPED_BY_USER; functional code/API check retained, no new screenshots/video',
              'official_checkers_on_copied_bytes':checks,'reproduction':reproduced,
              'hidden_test_accuracy':'UNKNOWN','identity_status':exported['submission_naming_status'],
              'not_a_full_rubric_acceptance':True,'visual_qa_must_be_recorded_separately':True}
    (package/'PACKAGE_AUDIT.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (package/'提交前必读.md').write_text('# 本轮交付\n\n同一冻结共享模型用于完整117图验证、平台源码和65图预测，所有指标与SHA见证据。\n\n组号、真实姓名学号和分工仍待定，正式命名待补；PPT和平台演示/截图/视频按用户要求不做，旧素材未混入本轮。源码ZIP不含数据/权重，权重独立附于weights。三checker仅证明格式，隐藏精度未知。\n\n源包已在全新目录解压并执行真实验证图推理与入口导入检查，复用已有依赖，不声称新环境安装或单图正式性能。Word/PDF逐页验收请查FINAL_AUDIT。\n',encoding='utf-8')
    hashes={str(path.relative_to(package).as_posix()):sha(path) for path in package.rglob('*') if path.is_file()}
    (package/'CHECKSUMS.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf-8')
    destination=package.with_name(package.name+'.zip')
    with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as archive:
        for path in package.rglob('*'):
            if path.is_file():archive.write(path,Path(package.name)/path.relative_to(package))
    print(json.dumps({'package':str(package),'zip':str(destination),'status':manifest['status']},ensure_ascii=False))


if __name__=='__main__':main()
