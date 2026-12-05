"""Print-size plotting only: preserve metrics/data and original evaluation figures."""
import csv
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from src.data import CLASS_NAMES
from src.inference import PALETTE

BASE=Path('research/20261205');EVAL=BASE/'final_evaluation';OUT=BASE/'report_figures'
OUT.mkdir(exist_ok=False)
read=lambda path:json.loads(path.read_text(encoding='utf-8'))
metrics=read(EVAL/'metrics.json');study=read(BASE/'yolo_results/summary.json')
plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5})
def height(path):
    im=Image.open(path);return im.height/im.width*6.2
def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(OUT/(name+'.'+ext),dpi=280)
    plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(6.2,height(BASE/'yolo_results/paired_final_epoch.png')))
for column,ax in enumerate(axes):
    for i,seed in enumerate([42,43,44]):
        ax.plot([0,1],[study['groups'][name]['last'][i][column] for name in ['111','312']],'-o',ms=3,lw=1,label=f'seed {seed}')
    ax.set_xticks([0,1],['111','312']);ax.set_title(['Raw Macro-mAP','Raw AP50','Raw foreground mIoU'][column]);ax.grid(alpha=.2)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.subplots_adjust(left=.08,right=.99,top=.87,bottom=.25,wspace=.45);save(fig,'paired_final_epoch')

fig,ax=plt.subplots(figsize=(6.2,height(EVAL/'metrics_by_class.png')))
x=np.arange(10)
for offset,key,label,color in [(-.25,'classification','Classification AP','#2878ad'),(0,'detection','Detection AP50','#d47b1f'),(.25,'segmentation','Segmentation IoU','#2f8d48')]:
    field={'classification':'AP','detection':'AP50','segmentation':'IoU'}[key]
    ax.bar(x+offset,[row[field] for row in metrics[key]],.25,label=label,color=color)
ax.set_xticks(x,CLASS_NAMES,rotation=30,ha='right',fontsize=8);ax.set_ylim(0,1.03);ax.set_ylabel('Validation score')
ax.legend(loc='lower left',ncol=3,bbox_to_anchor=(0,1),frameon=False);fig.tight_layout(pad=.5);save(fig,'metrics_by_class')

records=read(EVAL/'validation_predictions_and_truth.json');det=read(EVAL/'detection_pr.json')
y=np.asarray([r['class_targets'] for r in records]);prob=np.asarray([r['class_scores'] for r in records],np.float32)
fig,axes=plt.subplots(1,2,figsize=(6.2,height(EVAL/'precision_recall.png')))
for cls,name in enumerate(CLASS_NAMES):
    order=np.argsort(-prob[:,cls],kind='stable');s=prob[order,cls]
    boundaries=np.r_[np.where(np.diff(s)!=0)[0],len(s)-1]
    tp=np.cumsum(y[order,cls])[boundaries];recall=tp/max(1,y[:,cls].sum());precision=tp/(boundaries+1)
    color=PALETTE[cls+1]/255
    axes[0].step(np.r_[0,recall],np.r_[1,precision],where='post',color=color,label=name,lw=.9)
    axes[1].step(det[cls]['PR']['recall'],det[cls]['PR']['precision'],where='post',color=color,label=name,lw=.9)
for ax,title in zip(axes,['Classification PR','Detection PR (IoU 0.5)']):
    ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall',ylabel='Precision',title=title);ax.grid(alpha=.2)
axes[0].legend(loc='lower left',ncol=2,fontsize=6.8,frameon=False,columnspacing=.6,handlelength=1.2)
fig.tight_layout(pad=.4,w_pad=.7);save(fig,'precision_recall')

run=Path('outputs')/metrics['config']['run_name']
with (run/'history.csv').open(encoding='utf-8-sig') as f:history=list(csv.DictReader(f))
assert len(history)==60
epochs=[int(r['epoch']) for r in history]
fig,axes=plt.subplots(2,2,figsize=(6.2,height(EVAL/'training_curves.png')))
for key,label in [('train_loss','Train'),('val_loss','Validation')]:axes[0,0].plot(epochs,[float(r[key]) for r in history],label=label,lw=1)
for axis,prefix in [(axes[0,1],'train_'),(axes[1,0],'val_')]:
    for key,label in [('classification','Classification'),('detection','Detection'),('segmentation','Segmentation')]:
        axis.plot(epochs,[float(r[prefix+key]) for r in history],label=label,lw=1)
for key,label in [('val_cls_mAP','Macro-mAP'),('val_det_mAP50','AP50'),('val_seg_mIoU','Foreground mIoU')]:
    axes[1,1].plot(epochs,[float(r[key]) for r in history],label=label,lw=1)
axes[1,1].axvline(metrics['checkpoint_epoch'],color='#666666',ls='--',lw=.7)
for ax,title in zip(axes.flat,['Weighted joint loss','Raw train task losses','Raw validation task losses','Raw validation metrics']):
    ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.legend(fontsize=7)
fig.tight_layout(pad=.5,w_pad=.8,h_pad=.9);save(fig,'training_curves')
(OUT/'provenance.json').write_text(json.dumps({'purpose':'Legibility at printed6.2in; plotting only, no inference, training or metric changes.',
    'checkpoint_sha256':metrics['checkpoint_sha256'],'source_metrics_sha256':hashlib.sha256((EVAL/'metrics.json').read_bytes()).hexdigest(),
    'original_evaluation_images_preserved':True,'figures':[p.name for p in OUT.glob('*.png')]},indent=2),encoding='utf-8')
print('Generated four print-size figures from unchanged real metrics/history')
