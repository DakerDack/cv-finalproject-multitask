"""Joint loss: classification BCE + center/FCOS detection + CE/Dice segmentation.

The center head is a from-scratch anchor-free baseline, not YOLO/RetinaNet.
The optional FCOS head reuses torchvision focal/GIoU/centerness losses.
Its regression targets are positive feature-cell distances to the GT box edges.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from torch import nn

STRIDES = (8,16,32)

def build_detection_targets(detection, targets, device):
    cls_list=[]; box_list=[]; pos_list=[]
    for lvl, prediction in enumerate(detection):
        logits=prediction['logits']; b, c, h, w=logits.shape
        scores=torch.zeros_like(logits)
        box=torch.zeros((b,4,h,w),device=device)
        positive=torch.zeros((b,h,w),device=device,dtype=torch.bool)
        for bi,t in enumerate(targets):
            boxes=t['boxes'].to(device)
            classes=t['labels'].to(device)
            area_kept={}
            for bb,cls in zip(boxes,classes):
                xmin,ymin,xmax,ymax=[float(v) for v in bb]
                if xmin>=xmax or ymin>=ymax:continue
                side=math.sqrt((xmax-xmin)*(ymax-ymin))
                assigned=0 if side<64 else (1 if side<160 else 2)
                if assigned !=lvl:continue
                stride=STRIDES[lvl]
                cx=(xmin+xmax)*0.5;cy=(ymin+ymax)*0.5
                col=max(0,min(w-1,int(cx/stride)))
                row=max(0,min(h-1,int(cy/stride)))
                scores[bi,int(cls),row,col]=1.
                # One ltrb regressor per feature-cell. If multiple centers fall
                # in the same cell, choose the smaller box for regression.
                key=(bi,row,col)
                area=(xmax-xmin)*(ymax-ymin)
                if key in area_kept and area_kept[key] <= area:continue
                area_kept[key]=area
                gx=(col+0.5)*stride;gy=(row+0.5)*stride
                box[bi,:,row,col]=torch.tensor([
                    max(1e-3,(gx-xmin)/stride),max(1e-3,(gy-ymin)/stride),
                    max(1e-3,(xmax-gx)/stride),max(1e-3,(ymax-gy)/stride)
                ],device=device)
                positive[bi,row,col]=True
        cls_list.append(scores);box_list.append(box);pos_list.append(positive)
    return cls_list, box_list, pos_list

def detection_loss(predictions, targets, device):
    if 'centerness' in predictions[0]:
        from .fcos import fcos_loss
        parts=fcos_loss(predictions,targets,device)
        return parts['classification']+parts['bbox_ctrness'],parts['bbox_regression']
    targets_cls, targets_box, positives = build_detection_targets(predictions, targets,device)
    cls_total=predictions[0]['logits'].new_zeros(())
    box_total=cls_total.clone()
    for pred, gt_cls, gt_ltrb, positive in zip(predictions,targets_cls,targets_box,positives):
        logits=pred['logits']
        # Positive and negative terms normalized separately to avoid a vast
        # background overwhelming the sparse object-center supervision.
        per_pixel=F.binary_cross_entropy_with_logits(logits,gt_cls,reduction='none')
        numpos=int(gt_cls.sum().item())
        posloss=(per_pixel*gt_cls).sum()/max(1,numpos)
        negloss=(per_pixel*(1-gt_cls)).sum()/max(1,(gt_cls==0).sum().item())
        cls_total=cls_total+posloss+0.3*negloss
        if positive.any():
            # ltrb regressors emitted by softplus are nonnegative.
            pred_ltrb=pred['ltrb'].permute(0,2,3,1)[positive]
            gt=gt_ltrb.permute(0,2,3,1)[positive]
            box_total=box_total+F.smooth_l1_loss(pred_ltrb,gt,reduction='mean')
    return cls_total/3.0,box_total/3.0

def segmentation_loss(logits, mask):
    weight=logits.new_tensor([0.25]+[1.0]*10)
    ce=F.cross_entropy(logits,mask.long(),weight=weight,ignore_index=255)
    valid=mask!=255
    safe=mask.masked_fill(~valid,0)
    prob=logits.softmax(dim=1)[:,1:]
    truth=F.one_hot(safe.long(),11).permute(0,3,1,2)[:,1:].float()
    prob=prob*valid.unsqueeze(1)
    truth=truth*valid.unsqueeze(1)
    area=truth.sum(dim=(0,2,3))
    present=area>0
    if present.any():
        dice=(2*(prob*truth).sum(dim=(0,2,3))+1)/(prob.sum(dim=(0,2,3))+area+1)
        dice_loss=(1-dice[present]).mean()
    else:
        dice_loss=logits.sum()*0
    return ce,dice_loss

class JointLoss(nn.Module):
    def __init__(self, cls_weight=1.0,det_weight=1.0,seg_weight=1.0):
        super().__init__()
        self.cls_weight=cls_weight;self.det_weight=det_weight;self.seg_weight=seg_weight
    def forward(self,preds,batch):
        dev=preds['classification'].device
        loss_cls=F.binary_cross_entropy_with_logits(preds['classification'],batch['class_targets'].to(dev))
        hm_loss,box_loss=detection_loss(preds['detection'],batch['targets'],dev)
        ce,dice=segmentation_loss(preds['segmentation'],batch['masks'].to(dev))
        loss_det=hm_loss+box_loss
        loss_seg=ce+dice
        total=self.cls_weight*loss_cls+self.det_weight*loss_det+self.seg_weight*loss_seg
        return total,{
            'classification':loss_cls,'detection':loss_det,
            'det_heatmap':hm_loss,'det_bbox':box_loss,'segmentation':loss_seg,
            'seg_ce':ce,'seg_dice':dice,
        }
