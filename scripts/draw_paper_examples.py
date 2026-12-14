"""Readable scientific panels from saved real validation outputs; no inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import textwrap
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from src.data import CLASS_NAMES, read_annotations, rasterize_multilabel_native
from src.inference import PALETTE


def draw_boxes(ax, boxes, labels, scores=None):
    for index, (box, cls) in enumerate(zip(boxes,labels)):
        x1,y1,x2,y2 = box
        color = PALETTE[int(cls)+1]/255
        ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor=color,linewidth=.8))
        label = str(int(cls)+1) if scores is None else f'{int(cls)+1}:{scores[index]:.2f}'
        ax.text(x1,y1,label,fontsize=6,color='black',verticalalignment='bottom',
                bbox={'facecolor':'white','edgecolor':'none','alpha':.75,'pad':.3},clip_on=True)


def overlay(rgb, mask):
    result=rgb.copy(); foreground=mask>0
    result[foreground]=np.rint(.5*rgb[foreground]+.5*PALETTE[mask[foreground]]).astype(np.uint8)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    metrics=json.loads((args.evaluation/'metrics.json').read_text(encoding='utf-8'))
    records=json.loads((args.evaluation/'validation_predictions_and_truth.json').read_text(encoding='utf-8'))
    assert metrics['validation_images']==117 and metrics['test_data_used'] in [False,0]
    by_id={r['image_id']:r for r in records}
    annotations,images=read_annotations('data','train')
    regions={iid:[] for iid in by_id}
    for region in annotations['segmentation']['annotations']:
        if region['image_id'] in regions:
            regions[region['image_id']].append(region)
    args.output.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.size':9,'axes.titlesize':9,'font.family':'DejaVu Sans'})
    manifest={'checkpoint_sha256':metrics['checkpoint_sha256'],'source':'Saved full validation predictions, original course images/annotations and saved native masks; no model rerun, no generated image content.','cases':[]}
    for role, example in metrics['examples'].items():
        iid=example['image_id'];record=by_id[iid]
        rgb=np.asarray(Image.open(Path('data/train')/record['file_name']).convert('RGB'))
        mask=np.asarray(Image.open(args.evaluation/'masks'/f'{iid}_prediction.png'))
        gt_masks=rasterize_multilabel_native(images[iid],regions[iid])
        assert (gt_masks.sum(0)<=1).all() and mask.shape==rgb.shape[:2]
        gt=np.zeros(mask.shape,np.uint8)
        for cls in range(10):gt[gt_masks[cls]]=cls+1
        fig,axes=plt.subplots(1,2,figsize=(6.2,2.9),gridspec_kw={'width_ratios':[1,1.15]})
        axes[0].imshow(rgb);axes[0].axis('off');axes[0].set_title(f'Original | ID {iid}')
        scores=np.asarray(record['class_scores']);truth=np.asarray(record['class_targets']).astype(bool)
        axes[1].barh(np.arange(10),scores,color=['#2978b5' if t else '#b6bec6' for t in truth])
        axes[1].set_yticks(np.arange(10),CLASS_NAMES,fontsize=8)
        axes[1].invert_yaxis();axes[1].set_xlim(0,1.25);axes[1].set_xticks([0,.5,1]);axes[1].axvline(.5,color='black',ls='--',lw=.7)
        for cls,score in enumerate(scores):axes[1].text(max(.02,score+.02),cls,f'{score:.3f}',fontsize=7,va='center')
        axes[1].set_title('Image scores | blue = GT positive')
        fig.tight_layout(pad=.6,w_pad=.8)
        classification=args.output/f'{role}_{iid}_classification.png'
        fig.savefig(classification,dpi=280);fig.savefig(classification.with_suffix('.pdf'));plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(6.2,5.3))
        axes[0,0].imshow(rgb);axes[0,1].imshow(rgb)
        draw_boxes(axes[0,0],record['gt_boxes'],record['gt_labels'])
        detections=np.asarray(record['detections'],np.float32).reshape(-1,6)
        detections=detections[detections[:,4]>=.25]
        draw_boxes(axes[0,1],detections[:,:4],detections[:,5],detections[:,4])
        axes[1,0].imshow(overlay(rgb,gt));axes[1,1].imshow(overlay(rgb,mask))
        for ax,title in zip(axes.flat,['Detection GT (class ID)','Detection prediction (ID:score >= .25)','Segmentation GT','Segmentation prediction']):
            ax.axis('off');ax.set_title(title)
        foreground_ids=np.unique(mask);foreground_ids=foreground_ids[foreground_ids>0].astype(int)-1
        present=sorted(set(np.asarray(record['gt_labels']).tolist())|set(detections[:,5].astype(int).tolist())|set(foreground_ids.tolist()))
        legend=' | '.join(f'{i+1}={CLASS_NAMES[i]}' for i in present)
        fig.text(.5,.01,'\n'.join(textwrap.wrap(legend,90)),ha='center',va='bottom',fontsize=8)
        fig.tight_layout(pad=.6,rect=(0,.06,1,1))
        spatial=args.output/f'{role}_{iid}_spatial.png'
        fig.savefig(spatial,dpi=280);fig.savefig(spatial.with_suffix('.pdf'));plt.close(fig)
        manifest['cases'].append({'role':role,'image_id':iid,'files':[
            {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for path in [classification,spatial]],
            'truth':record['class_targets'],'scores':record['class_scores']})
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Drawn saved real cases:',[(c['role'],c['image_id']) for c in manifest['cases']])


if __name__=='__main__':main()
