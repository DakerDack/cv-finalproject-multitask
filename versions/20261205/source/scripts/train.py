"""Unified *joint* training loop with three real validation metrics.

Supports the original center baseline and a shared-FPN FCOS head; neither is YOLO11.
"""
from __future__ import annotations
import argparse,csv,json,random,sys,time,zipfile,hashlib,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data import UnifiedDataset,collate,rasterize_multilabel_native,read_annotations,restore_mask,native_detection_target
from src.losses import JointLoss
from src.metrics import SegmentationConfusion,classification_ap,detection_ap50,decode_detections
from src.model import UnifiedMultiTaskNet


def epoch_train(net,loader,criterion,opt,scaler,device):
    net.train();sums={};count=0
    for batch in loader:
        images=batch['images'].to(device);b=images.size(0)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            pred=net(images)
            loss,parts=criterion(pred,batch)
        if not bool(torch.isfinite(loss)):raise FloatingPointError('Non-finite loss')
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.0)
        scaler.step(opt);scaler.update()
        for k,val in {'loss':loss,**parts}.items():sums[k]=sums.get(k,0)+float(val.detach())*b
        count+=b
    return {k:v/max(1,count) for k,v in sums.items()}

@torch.inference_mode()
def validate(net,loader,data_root,device,conf_threshold=.001,criterion=None):
    net.eval()
    label_all=[];prob_all=[]
    seg=SegmentationConfusion();p_by_id={};g_by_id={}
    _,info=read_annotations(data_root,'train')
    loss_sums={};count=0
    import collections
    s_by_id=collections.defaultdict(list)
    ann=json.loads((Path(data_root)/'train/annotations_segmentation.json').read_text(encoding='utf-8'))
    for a in ann['annotations']:s_by_id[int(a['image_id'])].append(a)
    for batch in loader:
        preds=net(batch['images'].to(device))
        if criterion is not None:
            loss,parts=criterion(preds,batch)
            b=len(batch['targets']);count+=b
            for k,v in {'loss':loss,**parts}.items():loss_sums[k]=loss_sums.get(k,0)+float(v)*b
        prob_all.extend(preds['classification'].sigmoid().cpu().numpy())
        label_all.extend(batch['class_targets'].numpy())
        metas=[t['metadata'] for t in batch['targets']]
        boxes=decode_detections(preds['detection'],metas,threshold=conf_threshold)
        masks=preds['segmentation'].argmax(1).cpu().numpy().astype(np.uint8)
        for i,tar in enumerate(batch['targets']):
            iid=int(tar['image_id']);p_by_id[iid]=boxes[i]
            g_by_id[iid]=native_detection_target(loader.dataset.boxes[iid])
            native=restore_mask(masks[i],metas[i]);truth=rasterize_multilabel_native(info[iid],s_by_id[iid])
            seg.add(native,truth)
    ap_cls,map_cls=classification_ap(label_all,prob_all)
    ap_det,map_det,n_gt=detection_ap50(p_by_id,g_by_id)
    report={'classification_map':map_cls,'detection_map50':map_det,'segmentation_miou':seg.report()['miou'],
            'class_AP':ap_cls,'detection_AP50':ap_det,'detection_gt_count':n_gt,
            'segmentation':seg.report(),'detection_conf_threshold':conf_threshold,
            'validation_losses':{k:v/max(count,1) for k,v in loss_sums.items()}}
    return report


def json_safe(obj):
    if isinstance(obj,dict):return {k:json_safe(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [json_safe(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj,(int,np.integer)):return int(obj)
    return obj


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',default='data')
    p.add_argument('--split-file',default='artifacts/split_manifest.json')
    p.add_argument('--output-root',default='outputs')
    p.add_argument('--run-name',default='joint_baseline_v1')
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--imgsz',type=int,default=384)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--cls-weight',type=float,default=1.0)
    p.add_argument('--det-weight',type=float,default=1.0)
    p.add_argument('--seg-weight',type=float,default=1.0)
    p.add_argument('--no-pretrained',action='store_true')
    p.add_argument('--device',default='auto')
    p.add_argument('--torch-threads',type=int,default=4)
    p.add_argument('--resume',default=None,help='Resume optimizer/scheduler from a checkpoint into a NEW run directory')
    p.add_argument('--detector',choices=['center','fcos'],default='center')
    p.add_argument('--fpn-channels',type=int,default=96)
    p.add_argument('--augment',action='store_true',help='Synchronized horizontal/vertical training flips')
    p.add_argument('--init-from',default=None,help='Initialize all joint weights; start a new optimizer/schedule')
    p.add_argument('--save-candidates',action='store_true',help='Retain each joint epoch for final multi-objective selection')
    args=p.parse_args()
    torch.set_num_threads(args.torch_threads)
    if min(args.cls_weight,args.det_weight,args.seg_weight)<=0:
        raise ValueError('Three loss weights must each be >0 for genuine joint learning')
    if args.imgsz%32:raise ValueError('--imgsz must be divisible by 32')
    out=Path(args.output_root).resolve()/args.run_name
    if (out/'best_joint.pt').exists() or (out/'history.csv').exists():
        raise FileExistsError(f'Existing trained results would be overwritten: {out}; use another --run-name')
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(args.split_file).read_text(encoding='utf-8'))
    assert len(manifest['train_ids'])==len(set(manifest['train_ids']))==468
    assert len(manifest['val_ids'])==len(set(manifest['val_ids']))==117
    assert set(manifest['train_ids']).isdisjoint(manifest['val_ids']),'Train/validation leakage'
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    device=torch.device('cuda:0' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device))
    root=Path(args.data_root).resolve()
    tr=UnifiedDataset(root,'train',manifest['train_ids'],imgsz=args.imgsz,augment=args.augment)
    val=UnifiedDataset(root,'train',manifest['val_ids'],imgsz=args.imgsz)
    dl_train=DataLoader(tr,batch_size=args.batch_size,shuffle=True,num_workers=args.workers,collate_fn=collate,pin_memory=device.type=='cuda')
    dl_val=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=args.workers,collate_fn=collate,pin_memory=device.type=='cuda')
    net=UnifiedMultiTaskNet(pretrained=not args.no_pretrained,fpn_channels=args.fpn_channels,detector=args.detector).to(device)
    if args.init_from:
        checkpoint=torch.load(args.init_from,map_location=device,weights_only=False)
        net.load_state_dict(checkpoint['model'])
    criterion=JointLoss(cls_weight=args.cls_weight,det_weight=args.det_weight,seg_weight=args.seg_weight)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=args.lr*.03)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    config={**vars(args),'device_resolved':str(device),'architecture':f'UnifiedMultiTaskNet_ResNet18_FPN_{args.detector}',
            'train_images':len(tr),'val_images':len(val),
            'pretrained_source':'torchvision ResNet18 ImageNet1K_V1' if not args.no_pretrained else None}
    config['split_sha256']=hashlib.sha256(Path(args.split_file).read_bytes()).hexdigest()
    config['parameters']=sum(p.numel() for p in net.parameters())
    config['runtime']={'python':sys.version,'executable':sys.executable,'torch':torch.__version__,
                       'numpy':np.__version__,'cuda':torch.version.cuda,
                       'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                       'deterministic_algorithms':torch.are_deterministic_algorithms_enabled()}
    config['command']=[sys.executable,*sys.argv]
    if args.init_from:config['initial_checkpoint_sha256']=hashlib.sha256(Path(args.init_from).read_bytes()).hexdigest()
    (out/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    with zipfile.ZipFile(out/'source.zip','x') as z:
        for base in ['src','scripts','tests']:
            for file in Path(base).glob('*.py'):z.write(file,file)
        z.write(args.split_file,'artifacts/split_manifest.json')
    (out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Shared-backbone joint training:',str(device),'train',len(tr),'val',len(val))
    print('Weights:',args.cls_weight,args.det_weight,args.seg_weight,'epochs',args.epochs,
          'batch',args.batch_size,'size',args.imgsz,'pretrained',not args.no_pretrained,flush=True)
    best=-float('inf');rows=[];start_epoch=1
    if args.resume:
        checkpoint=torch.load(args.resume,map_location=device,weights_only=False)
        net.load_state_dict(checkpoint['model']);opt.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler']);scaler.load_state_dict(checkpoint['scaler'])
        start_epoch=checkpoint['epoch']+1
        if 'rng_state' in checkpoint:
            rng=checkpoint['rng_state']
            random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'].cpu())
            if device.type=='cuda':torch.cuda.set_rng_state_all([s.cpu() for s in rng['cuda']])
        else:print('Resume: historical checkpoint lacks RNG state; seed restart is not bitwise continuation',flush=True)
    for ep in range(start_epoch,args.epochs+1):
        tic=time.perf_counter()
        stats=epoch_train(net,dl_train,criterion,opt,scaler,device)
        metrics=validate(net,dl_val,root,device,criterion=criterion)
        vals=[metrics[k] for k in ['classification_map','detection_map50','segmentation_miou']]
        score=float(np.mean(vals)) if all(np.isfinite(v) for v in vals) else -float('inf')
        entry={'epoch':ep,'lr':opt.param_groups[0]['lr'],
               **{'train_'+k:round(float(v),6) for k,v in stats.items()},
               **{'val_'+k:round(float(v),6) for k,v in metrics['validation_losses'].items()},
               'val_cls_mAP':round(metrics['classification_map'],6),
               'val_det_mAP50':round(metrics['detection_map50'],6),
               'val_seg_mIoU':round(metrics['segmentation_miou'],6),
               'val_mean_score':round(score,6),
               'elapsed_seconds':round(time.perf_counter()-tic,1),
               'peak_gpu_mb':round(torch.cuda.max_memory_allocated()/2**20,1) if device.type=='cuda' else 0}
        rows.append(entry)
        with (out/'history.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        if score>best:
            best=score
            torch.save({'model':net.state_dict(),'config':config,'best_epoch':ep,'validation':metrics},out/'best_joint.pt')
            (out/'best_metrics.json').write_text(json.dumps(json_safe(metrics),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        if args.save_candidates:
            candidates=out/'checkpoints';candidates.mkdir(exist_ok=True)
            torch.save({'model':net.state_dict(),'config':config,'best_epoch':ep,'validation':metrics},candidates/f'epoch_{ep:03d}.pt')
        print(f'Epoch {ep:03d}/{args.epochs} | Train {stats["loss"]:.4f} | cls mAP {metrics["classification_map"]:.4f} | det AP50 {metrics["detection_map50"]:.4f} | seg mIoU {metrics["segmentation_miou"]:.4f} | best avg {best:.4f}',flush=True)
        scheduler.step()
        torch.save({'model':net.state_dict(),'config':config,'epoch':ep,'optimizer':opt.state_dict(),
                    'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'validation':metrics,
                    'rng_state':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
                                 'cuda':torch.cuda.get_rng_state_all() if device.type=='cuda' else []}},out/'last_joint.pt')
    print('Finished. Best joint model:',out/'best_joint.pt')

if __name__=='__main__':main()
