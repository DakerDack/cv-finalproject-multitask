"""COCO-style synchronized classification + detection + segmentation dataset.

Train/validation use exactly the same image IDs. Geometric image, boxes and
segmentation mask transforms are synchronized (letterbox without distortion).
"""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLASS_NAMES = (
    'airplane','ship','storage_tank','baseball_diamond','tennis_court',
    'basketball_court','ground_track_field','harbor','bridge','vehicle'
)
MEAN=np.asarray([.485,.456,.406],np.float32)
STD=np.asarray([.229,.224,.225],np.float32)


def read_annotations(root:Path, split:str):
    root=Path(root)
    files={kind:json.loads((root/split/f'annotations_{kind}.json').read_text(encoding='utf-8-sig'))
           for kind in ['classification','detection','segmentation']}
    maps=[]
    for kind,data in files.items():
        mapping={int(im['id']):im for im in data['images']}
        assert len(mapping)==len(data['images']), f'{kind}: duplicate image IDs'
        cats={int(x['id']):x['name'] for x in data['categories']}
        assert tuple(cats[i] for i in range(1,11))==CLASS_NAMES,(kind,'incorrect class IDs')
        maps.append(mapping)
    assert set(maps[0])==set(maps[1])==set(maps[2]),'Image ID sets do not match'
    for iid in maps[0]:
        assert all(m[iid]['file_name']==maps[0][iid]['file_name'] and
                   int(m[iid]['width'])==int(maps[0][iid]['width']) and
                   int(m[iid]['height'])==int(maps[0][iid]['height']) for m in maps),f'Image metadata mismatch {iid}'
        assert (root/split/maps[0][iid]['file_name']).is_file(),f'Missing image {iid}'
    return files, maps[0]


def check_data(root):
    train, tr_images=read_annotations(root,'train')
    test, test_images=read_annotations(root,'test')
    assert len(tr_images)==585 and len(test_images)==65, 'Unexpected number of images'
    cls_labels=train['classification']['image_labels']
    assert len(cls_labels)==585
    ids={int(x['image_id']) for x in cls_labels}
    assert ids==set(tr_images), 'Missing or duplicate classification labels'
    assert len(train['detection']['annotations'])==len(train['segmentation']['annotations'])==3528
    assert not test['classification'].get('image_labels')
    assert not test['detection'].get('annotations')
    assert not test['segmentation'].get('annotations')
    return train,tr_images,test,test_images


def native_detection_target(annotations):
    """Native GT directly from teacher JSON, without a resize/inverse round trip."""
    boxes=[];labels=[]
    for a in annotations:
        x,y,w,h=map(float,a['bbox'])
        boxes.append([x,y,x+w,y+h]);labels.append(int(a['category_id'])-1)
    return {'boxes':np.asarray(boxes,dtype=np.float32).reshape(-1,4),
            'labels':np.asarray(labels,dtype=np.int32)}


def build_id_split(root, out_file, seed=42, val_ratio=.2, trials=1000):
    """Deterministic class-count-balanced image-ID split; never touches test IDs."""
    files, images,_,_=check_data(root)
    rng=np.random.default_rng(seed)
    ids=sorted(images)
    k=round(len(ids)*val_ratio)
    regions=defaultdict(Counter)
    for a in files['segmentation']['annotations']:
        regions[int(a['image_id'])][int(a['category_id'])]+=1
    count=np.asarray([[regions[i][j] for j in range(1,11)] for i in ids],dtype=np.int32)
    desired=count.sum(0)*val_ratio
    best=None
    for t in range(trials):
        index=np.sort(rng.choice(len(ids),size=k,replace=False))
        v=count[index].sum(0)
        if (v==0).any() or (count.sum(0)-v==0).any():continue
        score=float(np.mean(abs(v-desired)/np.maximum(desired,1)))
        if best is None or score<best[0]:best=(score,index)
    if best is None:raise RuntimeError('Cannot produce train/validation split with all 10 classes')
    valid={ids[int(j)] for j in best[1]}
    manifest={
        'seed':seed,'ratio':val_ratio,'train_ids':[i for i in ids if i not in valid],
        'val_ids':sorted(valid),'train_images':len(ids)-len(valid),'val_images':len(valid),
        'class_counts':{CLASS_NAMES[j]:{
            'train':int(count[:,j].sum()-count[best[1],j].sum()),
            'val':int(count[best[1],j].sum())} for j in range(10)},
        'source':'train-only original annotations; test images not used'
    }
    out_file=Path(out_file)
    out_file.parent.mkdir(parents=True,exist_ok=True)
    if out_file.is_file():
        old=json.loads(out_file.read_text(encoding='utf-8-sig'))
        if old['train_ids']!=manifest['train_ids'] or old['val_ids']!=manifest['val_ids']:
            raise FileExistsError('Existing split differs. Will not overwrite; use a new output filename.')
    out_file.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    return manifest


def rasterize_native(im, annotations):
    w,h=int(im['width']),int(im['height'])
    mask=np.zeros((h,w),dtype=np.uint8)
    for a in annotations:
        c=int(a['category_id']);assert 1<=c<=10
        for polygon in a['segmentation']:
            if len(polygon)<6 or len(polygon)%2:raise ValueError('Bad segmentation polygon')
            pts=np.asarray(polygon,dtype=np.float32).reshape(-1,2)
            pts[:,0]=np.clip(pts[:,0],0,w-1)
            pts[:,1]=np.clip(pts[:,1],0,h-1)
            cv2.fillPoly(mask,[np.rint(pts).astype(np.int32)],c)
    return mask


def rasterize_multilabel_native(im, annotations):
    """Independent class unions for evaluation, preserving cross-class overlaps."""
    w,h=int(im['width']),int(im['height'])
    mask=np.zeros((10,h,w),dtype=np.uint8)
    for a in annotations:
        c=int(a['category_id']);assert 1<=c<=10
        for polygon in a['segmentation']:
            if len(polygon)<6 or len(polygon)%2:raise ValueError('Bad segmentation polygon')
            pts=np.asarray(polygon,dtype=np.float32).reshape(-1,2)
            pts[:,0]=np.clip(pts[:,0],0,w-1)
            pts[:,1]=np.clip(pts[:,1],0,h-1)
            cv2.fillPoly(mask[c-1],[np.rint(pts).astype(np.int32)],1)
    return mask.astype(bool)


def letterbox(image, mask=None, size=512):
    h,w=image.shape[:2]
    if size%32:raise ValueError('Input size must be divisible by 32')
    scale=min(size/w,size/h)
    nw=max(1,min(size,round(w*scale)));nh=max(1,min(size,round(h*scale)))
    left,top=(size-nw)//2,(size-nh)//2
    resized=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)
    result=np.full((size,size,3),114,dtype=np.uint8)
    result[top:top+nh,left:left+nw]=resized
    m=None
    if mask is not None:
        m=np.full((size,size),255,dtype=np.uint8) # padding ignored during loss
        m[top:top+nh,left:left+nw]=cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_NEAREST)
    return result,m,{'width':w,'height':h,'size':size,'scale_x':nw/w,'scale_y':nh/h,
                     'pad_left':left,'pad_top':top,'inner_width':nw,'inner_height':nh}


def restore_mask(resized_mask,meta):
    a,b=meta['pad_left'],meta['pad_top']
    crop=resized_mask[b:b+meta['inner_height'],a:a+meta['inner_width']]
    return cv2.resize(crop,(meta['width'],meta['height']),interpolation=cv2.INTER_NEAREST)


def input_tensor(image):
    x=(image.astype(np.float32)/255-MEAN)/STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1)))


class UnifiedDataset(Dataset):
    def __init__(self,root,split='train',ids=None,imgsz=512,augment=False):
        self.root=Path(root);self.split=split;self.imgsz=imgsz
        self.augment=augment
        if augment and split!='train':raise ValueError('Augmentation is only for training')
        self.files,self.images=read_annotations(self.root,split)
        self.ids=sorted(self.images) if ids is None else sorted(int(i) for i in ids)
        assert set(self.ids)<=set(self.images)
        self.class_map={int(x['image_id']):x['category_ids'] for x in self.files['classification'].get('image_labels',[])}
        self.boxes=defaultdict(list);self.regions=defaultdict(list)
        for ann in self.files['detection'].get('annotations',[]):self.boxes[int(ann['image_id'])].append(ann)
        for ann in self.files['segmentation'].get('annotations',[]):self.regions[int(ann['image_id'])].append(ann)
    def __len__(self):return len(self.ids)
    def __getitem__(self,index):
        iid=self.ids[index]
        info=self.images[iid]
        path=self.root/self.split/info['file_name']
        bgr=cv2.imread(str(path))
        if bgr is None:raise ValueError(f'Cannot read {path}')
        img=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        if img.shape[:2]!=(int(info['height']),int(info['width'])):
            raise ValueError(f'Image size differs from metadata: {path}')
        mask=rasterize_native(info,self.regions[iid]) if self.split=='train' else None
        image,mask,meta=letterbox(img,mask,self.imgsz)
        cls=torch.zeros(10,dtype=torch.float32)
        for category in self.class_map.get(iid,[]): cls[int(category)-1]=1.
        boxes=[];labels=[]
        for a in self.boxes[iid]:
            x,y,w,h=map(float,a['bbox'])
            x0=x*meta['scale_x']+meta['pad_left'];y0=y*meta['scale_y']+meta['pad_top']
            x1=(x+w)*meta['scale_x']+meta['pad_left']
            y1=(y+h)*meta['scale_y']+meta['pad_top']
            x0=max(0,min(self.imgsz,x0));x1=max(0,min(self.imgsz,x1))
            y0=max(0,min(self.imgsz,y0));y1=max(0,min(self.imgsz,y1))
            if x1>x0 and y1>y0:
                boxes.append([x0,y0,x1,y1]);labels.append(int(a['category_id'])-1)
        boxes=np.asarray(boxes,dtype=np.float32).reshape(-1,4)
        if self.augment:
            if np.random.random()<.5:
                image=np.flip(image,axis=1);mask=np.flip(mask,axis=1)
                boxes[:,[0,2]]=self.imgsz-boxes[:,[2,0]]
            if np.random.random()<.5:
                image=np.flip(image,axis=0);mask=np.flip(mask,axis=0)
                boxes[:,[1,3]]=self.imgsz-boxes[:,[3,1]]
        sample={
            'image':input_tensor(image),'cls':cls,
            'boxes':torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),
            'labels':torch.tensor(labels,dtype=torch.long),
            'mask':torch.from_numpy(np.ascontiguousarray(mask.astype(np.int64))) if mask is not None else None,
            'image_id':int(iid),'metadata':meta
        }
        return sample


def collate(batch):
    images=torch.stack([b['image'] for b in batch],dim=0)
    cls=torch.stack([b['cls'] for b in batch],dim=0)
    result={'images':images,'class_targets':cls,
            'targets':[{'boxes':b['boxes'],'labels':b['labels'],'image_id':b['image_id'],
                        'metadata':b['metadata']} for b in batch]}
    if all(b['mask'] is not None for b in batch):result['masks']=torch.stack([b['mask'] for b in batch],dim=0)
    return result
