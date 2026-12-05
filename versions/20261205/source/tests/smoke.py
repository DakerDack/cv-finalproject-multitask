"""Smoke test the exact rubric's key requirement: three heads share encoder gradients."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.model import UnifiedMultiTaskNet
from src.losses import JointLoss
from src.data import UnifiedDataset,collate,check_data

def test_shared_gradients(net,pred,batch):
    for head in ['classification','detection','segmentation']:
        net.zero_grad(set_to_none=True)
        criterion=JointLoss()
        full, parts=criterion(pred,batch)
        if head=='classification': value=parts['classification']
        elif head=='detection': value=parts['detection']
        else: value=parts['segmentation']
        value.backward(retain_graph=True)
        grad=net.backbone.layer2[0].conv1.weight.grad
        norm=float(grad.detach().abs().sum()) if grad is not None else 0.0
        if not (norm>0 and torch.isfinite(grad).all()):
            raise AssertionError(f'{head} task did not backprop into the shared encoder')
        print(f'SHARED ENCODER GRADIENT [{head:14s}]: {norm:.6f} PASS')
    net.zero_grad(set_to_none=True)
    total, parts=JointLoss()(pred,batch)
    total.backward()
    print('Joint loss:',float(total.detach()),'terms:',{k:round(float(v.detach()),4) for k,v in parts.items()})
    weight=net.backbone.layer2[0].conv1.weight
    before=weight.detach().clone()
    torch.optim.SGD(net.parameters(),lr=1e-4).step()
    change=float((weight.detach()-before).abs().sum())
    assert change>0,'Joint optimizer step did not update shared backbone'
    print(f'JOINT SHARED BACKBONE UPDATE: {change:.6f} PASS')
    return float(total.detach())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',default='data')
    p.add_argument('--imgsz',type=int,default=128)
    p.add_argument('--device',default='cpu')
    p.add_argument('--detector',choices=['center','fcos'],default='center')
    args=p.parse_args()
    torch.set_num_threads(2)
    check_data(Path(args.data_root))
    data=UnifiedDataset(args.data_root,'train',imgsz=args.imgsz)
    sample=data[0]
    assert sample['image'].shape==(3,args.imgsz,args.imgsz)
    assert sample['mask'].shape==(args.imgsz,args.imgsz)
    assert sample['cls'].shape==(10,)
    assert len(sample['boxes'])==len(sample['labels'])
    batch=collate([sample])
    model=UnifiedMultiTaskNet(pretrained=False,detector=args.detector).to(args.device)
    model.train()
    pred=model(batch['images'].to(args.device))
    assert pred['classification'].shape==(1,10)
    assert pred['segmentation'].shape==(1,11,args.imgsz,args.imgsz)
    strides=(4,8,16,32) if args.detector=='fcos' else (8,16,32)
    assert len(pred['detection'])==len(strides)
    assert [x['logits'].shape[2:] for x in pred['detection']]==[(args.imgsz//s,args.imgsz//s) for s in strides]
    test_shared_gradients(model,pred,batch)
    print('PASS: all three heads share a jointly trainable encoder.')

if __name__=='__main__':main()
