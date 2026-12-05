"""Per-task validation tools. All coordinates are converted to ORIGINAL image pixels."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
import torch
from torchvision.ops import nms
from .data import CLASS_NAMES,restore_mask

STRIDES=(8,16,32)

def box_iou_np(a,b):
    if len(a)==0 or len(b)==0:return np.zeros((len(a),len(b)),np.float32)
    lt=np.maximum(a[:,None,:2],b[None,:,:2]);rb=np.minimum(a[:,None,2:],b[None,:,2:])
    wh=np.maximum(0,rb-lt);inter=wh[:,:,0]*wh[:,:,1]
    aa=np.maximum(0,a[:,2]-a[:,0])*np.maximum(0,a[:,3]-a[:,1])
    bb=np.maximum(0,b[:,2]-b[:,0])*np.maximum(0,b[:,3]-b[:,1])
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-8)

def to_original_boxes(boxes,meta):
    if len(boxes)==0:return np.zeros((0,4),np.float32)
    b=np.asarray(boxes,dtype=np.float32).reshape(-1,4).copy()
    b[:,[0,2]]=(b[:,[0,2]]-meta['pad_left'])/meta['scale_x']
    b[:,[1,3]]=(b[:,[1,3]]-meta['pad_top'])/meta['scale_y']
    b[:,[0,2]]=np.clip(b[:,[0,2]],0,meta['width'])
    b[:,[1,3]]=np.clip(b[:,[1,3]],0,meta['height'])
    return b

@torch.no_grad()
def decode_detections(detection, metas, threshold=.05, max_det=300, top_k=500, iou=.6):
    """Center/FCOS decode and per-class NMS; native [N,6] x1,y1,x2,y2,score,class0."""
    if 'centerness' in detection[0]:
        from .fcos import decode_fcos
        return decode_fcos(detection,metas,threshold,max_det,top_k,iou)
    batch=len(metas)
    output=[]
    for bi in range(batch):
        chunks=[]
        for lvl,head in enumerate(detection):
            scores=head['logits'][bi].sigmoid().detach()
            ltrb=head['ltrb'][bi].detach()
            c,h,w=scores.shape
            flat=scores.reshape(-1)
            k=min(top_k,int(flat.numel()))
            vals,idx=flat.topk(k)
            selected=vals>=threshold
            if not selected.any():continue
            vals=vals[selected];idx=idx[selected]
            cls_idx=torch.div(idx,h*w,rounding_mode='floor')
            cell=idx % (h*w)
            row=torch.div(cell,w,rounding_mode='floor');col=cell % w
            stride=STRIDES[lvl]
            x=(col.float()+.5)*stride;y=(row.float()+.5)*stride
            dist=ltrb[:,row,col]*stride
            xyxy=torch.stack([x-dist[0],y-dist[1],x+dist[2],y+dist[3]],dim=1)
            xyxy[:,0::2].clamp_(0,w*stride)
            xyxy[:,1::2].clamp_(0,h*stride)
            chunks.append(torch.cat([xyxy,vals[:,None],cls_idx.float()[:,None]],dim=1))
        if not chunks:
            output.append(np.zeros((0,6),np.float32));continue
        allp=torch.cat(chunks,dim=0)
        keep=[]
        for cls in range(10):
            cidx=torch.nonzero(allp[:,5]==cls,as_tuple=False).flatten()
            if not len(cidx):continue
            remaining=nms(allp[cidx,:4],allp[cidx,4],iou)
            keep.append(cidx[remaining])
        if not keep:
            output.append(np.zeros((0,6),np.float32));continue
        selected=torch.cat(keep)
        selected=selected[allp[selected,4].argsort(descending=True)[:max_det]]
        out=allp[selected].cpu().numpy().astype(np.float32)
        out[:,:4]=to_original_boxes(out[:,:4],metas[bi])
        valid=(out[:,2]>out[:,0])&(out[:,3]>out[:,1])
        output.append(out[valid])
    return output


def average_precision_101(scores, correct, positive_count):
    """COCO-style 101 recall-point interpolated AP for a single IoU threshold."""
    if positive_count<=0:return float('nan')
    if not scores:return 0.
    order=np.argsort(-np.asarray(scores),kind='stable')
    tp=np.cumsum(np.asarray(correct,dtype=np.float64)[order])
    fp=np.cumsum(1-np.asarray(correct,dtype=np.float64)[order])
    recall=tp/positive_count
    precision=tp/np.maximum(1,tp+fp)
    precision=np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.mean([np.max(precision[recall>=r],initial=0.) for r in np.linspace(0,1,101)]))


def classification_ap(targets, scores):
    """Image-level multi-label AP: step-integrated precision-recall (sklearn convention)."""
    y=np.asarray(targets,dtype=np.int32);s=np.asarray(scores,dtype=np.float32)
    out=[]
    for k in range(10):
        truth=y[:,k];positive=int(truth.sum())
        if positive==0:
            out.append(float('nan'));continue
        # Stable score grouping matches standard AP for tied confidence values.
        order=np.argsort(-s[:,k],kind='stable')
        truth=truth[order];score=s[order,k]
        boundaries=np.r_[np.where(np.diff(score)!=0)[0],len(score)-1]
        tp=np.cumsum(truth)[boundaries]
        denom=boundaries+1
        precision=tp/denom
        recalls=tp/positive
        delta=np.diff(np.r_[0,recalls])
        out.append(float(np.sum(delta*precision)))
    return out,float(np.nanmean(out))

def detection_ap50(pred_by_image,gt_by_image):
    """Ground truths/predictions in native pixel units, matching by descending scores."""
    aps=[];n_gt=[]
    for c in range(10):
        truths={}
        for iid,gt in gt_by_image.items():
            a=np.asarray(gt['boxes'],np.float32).reshape(-1,4)
            labels=np.asarray(gt['labels'],np.int32)
            truths[iid]=a[labels==c]
        pos=sum(len(a) for a in truths.values())
        n_gt.append(pos)
        ranked=[]
        for iid,preds in pred_by_image.items():
            for p in preds:
                if int(p[5])==c:ranked.append((float(p[4]),iid,np.asarray(p[:4],np.float32)))
        ranked.sort(key=lambda x:-x[0])
        marked={iid:np.zeros(len(t),dtype=bool) for iid,t in truths.items()}
        scores=[];correct=[]
        for score,iid,box in ranked:
            scores.append(score)
            g=truths.get(iid,np.zeros((0,4),np.float32))
            if len(g)==0:correct.append(0);continue
            ious=box_iou_np(box[None],g)[0]
            for j,match in enumerate(marked[iid]):
                if match:ious[j]=-1.
            best=int(np.argmax(ious))
            if ious[best]>=.5:
                marked[iid][best]=True;correct.append(1)
            else: correct.append(0)
        aps.append(average_precision_101(scores,correct,pos))
    return aps,float(np.nanmean(aps)),n_gt


class SegmentationConfusion:
    def __init__(self):
        self.tp=np.zeros(10,dtype=np.int64)
        self.union=np.zeros(10,dtype=np.int64)
        self.gt_pixels=np.zeros(10,dtype=np.int64)
        self.pred_pixels=np.zeros(10,dtype=np.int64)
    def add(self,pred,gt):
        if gt.ndim==3:
            if gt.shape!=(10,*pred.shape):raise ValueError('prediction and GT shape mismatch')
        elif pred.shape!=gt.shape:raise ValueError('prediction and GT shape mismatch')
        for c in range(1,11):
            a=(pred==c);b=gt[c-1].astype(bool) if gt.ndim==3 else (gt==c)
            self.tp[c-1]+=int((a&b).sum());self.union[c-1]+=int((a|b).sum())
            self.gt_pixels[c-1]+=int(b.sum());self.pred_pixels[c-1]+=int(a.sum())
    def report(self):
        iou=np.divide(self.tp,self.union,out=np.full(10,np.nan),where=self.union>0)
        return {'class_iou':iou.tolist(),'miou':float(np.nanmean(iou)),
                'class_tp':self.tp.tolist(),'class_fp':(self.pred_pixels-self.tp).tolist(),
                'class_fn':(self.gt_pixels-self.tp).tolist(),
                'gt_pixels':self.gt_pixels.tolist(),
                'valid_foreground_classes':int((self.union>0).sum())}
