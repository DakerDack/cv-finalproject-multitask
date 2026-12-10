"""Regenerate figures from saved evidence with SciPilot and Nature contracts."""
from pathlib import Path
import sys,json,hashlib,csv,re
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE/'figure_deps'))
sys.path.insert(0,'C:/Users/DAKER/.codex/skills/scipilot-figure-skill/scripts')
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
plt.rcParams['font.family']='sans-serif'
plt.rcParams['font.sans-serif']=['Arial','DejaVu Sans','Liberation Sans']
plt.rcParams['svg.fonttype']='none'
import numpy as np
import pandas as pd
from PIL import Image,ImageOps
from setup_style import setup_style
from profile_data import profile_data
from visual_qa import audit_layout,render_preview

OUT=BASE/'figures';OUT.mkdir(exist_ok=True)
R=ROOT/'research/20261205'
WINE='#8C0A41';BLUE='#527EAF';TEAL='#42949E';GRAY='#8F949A';GOLD='#C79C60'
METRICS=['classification_map','detection_map50','segmentation_miou']
LABELS=['Macro-mAP','Detection mAP50','Foreground mIoU']
SHORT=['Airplane','Ship','Tank','Baseball','Tennis','Basketball','Track','Harbor','Bridge','Vehicle']
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
setup_style(journal='nature',lang='en',use_sciplots=False)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
 'svg.fonttype':'none','pdf.fonttype':42,'font.size':13,'axes.titlesize':14,'axes.labelsize':13,
 'xtick.labelsize':11,'ytick.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,
 'legend.fontsize':11,'legend.frameon':False,'figure.constrained_layout.use':False})

# Canonical save_pub_set from nature-figure/references/api.md, unchanged algorithm.
def save_pub_set(fig,out_dir,stem,formats=('svg','pdf','tiff'),dpi=600,bbox_inches='tight',close=True):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True);saved=[]
    for fmt in formats:
        p=str(out/f'{stem}.{fmt}');kw={}
        if fmt in ('svg','pdf','tiff','png')and bbox_inches:kw['bbox_inches']=bbox_inches
        fig.savefig(p,dpi=dpi,**kw);saved.append(p)
    if close:plt.close(fig)
    return saved

manifest=[]
def finish(fig,stem,source,claim,details):
    fig.canvas.draw();issues=audit_layout(fig)
    if any(x[0]=='FAIL'for x in issues):raise AssertionError((stem,issues))
    render_preview(fig,str(OUT/(stem+'.png')),dpi=190)
    files=save_pub_set(fig,OUT,stem)
    ImageOps.grayscale(Image.open(OUT/(stem+'.png'))).save(OUT/(stem+'_gray.png'))
    manifest.append({'stem':stem,'claim':claim,'details':details,'source':[{'path':str(p.relative_to(ROOT)),'sha256':sha(p)}for p in source],
                     'qa_issues':issues,'files':files,'size_inches':list(fig.get_size_inches()),'backend':'Python matplotlib only'})

def panels(n=3,height=3.8):
    fig,axes=plt.subplots(1,n,figsize=(11.6,height),squeeze=False);fig.subplots_adjust(left=.075,right=.98,bottom=.20,top=.84,wspace=.4)
    return fig,axes[0]

def main():
    a=read(R/'loss_results/summary.json');y=read(R/'yolo_results/summary.json');m=read(R/'final_evaluation/metrics.json')
    b=read(R/'final_vs_old_bootstrap.json');data=read(R/'data_audit.json');perf=read(R/'performance_results/summary.json')
    rows=[]
    for study,j in [('factorial',a),('yolo',y)]:
        for group,d in j['groups'].items():
            for point in ['best','last']:
                for seed,values in zip(d.get('seeds',[42,43,44]),d[point]):rows.append({'study':study,'recipe':str(group),'point':point,'seed':str(seed),**dict(zip(METRICS,values))})
    df=pd.DataFrame(rows);df.to_csv(OUT/'source_run_metrics.csv',index=False)
    prof=profile_data(df,group_cols=['study','recipe','point']);(OUT/'scipilot_data_profile.json').write_text(json.dumps(prof,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    # Small n: every seed remains visible. No categorical trend lines.
    for stem,j,point in [('loss12_last',a,'last'),('loss12_best',a,'best'),('yolo6_best',y,'best'),('yolo6_last',y,'last')]:
        fig,ax=panels();groups=list(j['groups']);colors=[BLUE,TEAL,GOLD];markers=['o','s','^']
        for k,axis in enumerate(ax):
            for gidx,g in enumerate(groups):
                vals=np.array(j['groups'][g][point])[:,k]
                for si,v in enumerate(vals):axis.scatter(gidx+(si-1)*.10,v,s=56,color=colors[si],marker=markers[si],edgecolors='white',linewidth=.5,zorder=3,label=f'seed {42+si}'if gidx==0 else None)
                axis.errorbar(gidx,vals.mean(),yerr=vals.std(ddof=1),fmt='_',color='#333333',capsize=4,ms=18,lw=1.4,zorder=2)
            axis.set_xticks(range(len(groups)),groups);axis.set_title(LABELS[k]);axis.grid(axis='y',alpha=.16);axis.set_xlabel('Loss weights (cls : det : seg)')
        fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1),ncol=3)
        source=R/('loss_results'if stem.startswith('loss')else'yolo_results')/'summary.json'
        finish(fig,stem,[source],'Individual seeds expose task trade-offs',f'{point}; n=3 per recipe; individual points; black mean +/- sample SD; zoomed score axes; descriptive only')
    fig,ax=panels(2,4.2)
    for k,(field,title)in enumerate([('images','Image-level positive support'),('instances','Detection instances')]):
        tr=np.array([data['class_distribution']['train'][n][field]for n in data['class_order']]);va=np.array([data['class_distribution']['val'][n][field]for n in data['class_order']]);pos=np.arange(10)
        ax[k].barh(pos-.18,tr,.34,color=BLUE,label='Train');ax[k].barh(pos+.18,va,.34,color=WINE,label='Validation');ax[k].set_yticks(pos,SHORT);ax[k].invert_yaxis();ax[k].set_title(title);ax[k].set_xlabel('Count');ax[k].set_xlim(0,max(tr)*1.10)
    fig.subplots_adjust(left=.12,wspace=.47,bottom=.15);fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=2)
    finish(fig,'data_support',[R/'data_audit.json'],'Class support is imbalanced in the fixed split','Counts, not independent experimental replicates; same468/117 split')
    fig,ax=panels(3,3.6)
    for k,axis in enumerate(ax):
        old=b['baseline_point'][k];new=b['candidate_point'][k];axis.plot([old,new],[0,1],color='#CCD1D5',lw=2);axis.scatter([old,new],[0,1],color=[GRAY,WINE],s=90);axis.set_xlim(0,1.04);axis.set_ylim(-.5,1.5);axis.set_yticks([0,1],['Old shared FCOS','Final shared YOLO']);axis.set_title(LABELS[k]);axis.set_xlabel('Validation score');axis.text(old,0.2,f'{old:.6f}',ha='center',fontsize=11);axis.text(new,1.18,f'{new:.6f}',ha='right',fontsize=11)
    fig.subplots_adjust(left=.12,wspace=.6)
    finish(fig,'final_comparison',[R/'final_vs_old_bootstrap.json'],'The final system improves all three development-validation scores','Fixed117; different architecture/initialization/budget; system comparison, not a single-factor effect')
    fig,ax=panels(1,3.4);axis=ax[0];ci=np.array(b['candidate_minus_baseline_percentiles_2.5_50_97.5']);point=np.array(b['candidate_point'])-b['baseline_point']
    for i in range(3):axis.plot([ci[0,i],ci[2,i]],[i,i],color=[BLUE,TEAL,WINE][i],lw=3);axis.scatter(point[i],i,color=[BLUE,TEAL,WINE][i],s=90);axis.text(ci[2,i]+.003,i,f'[{ci[0,i]:.4f}, {ci[2,i]:.4f}]',va='center',fontsize=12)
    axis.axvline(0,color=GRAY,ls='--');axis.set_yticks(range(3),LABELS);axis.set_xlim(-.006,.107);axis.set_ylim(2.5,-.5);axis.set_xlabel('Final minus old score, with conditional 95% percentile interval');fig.subplots_adjust(left=.22,bottom=.22,top=.9)
    finish(fig,'bootstrap_delta',[R/'final_vs_old_bootstrap.json'],'Conditional paired-image intervals support the observed difference','2000 draws,117 images; fixed chosen checkpoints; no selection-bias/training/geographic adjustment;1969 full-class-support draws')
    fig,ax=panels(1,4.2);matrix=np.array([[m['classification'][i]['AP'],m['detection'][i]['AP50'],m['segmentation'][i]['IoU']]for i in range(10)])
    im=ax[0].pcolormesh(np.arange(4)-.5,np.arange(11)-.5,matrix,cmap='Blues',vmin=0,vmax=1,shading='flat',rasterized=False)
    ax[0].set_ylim(9.5,-.5)
    for i in range(10):
        for j in range(3):ax[0].text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',color='white'if matrix[i,j]>.72 else'#333333',fontsize=13)
    ax[0].set_yticks(range(10),SHORT);ax[0].set_xticks(range(3),LABELS)
    colorbar=fig.colorbar(im,ax=ax[0],label='Score (0 to 1)',fraction=.035,pad=.05)
    colorbar.solids.set_rasterized(False)
    fig.subplots_adjust(left=.17,right=.88,bottom=.14,top=.96)
    finish(fig,'classwise_heatmap',[R/'final_evaluation/metrics.json'],'Ship segmentation is the largest class-level weakness','AP,AP50 and foreground IoU use different definitions; values are not a common pooled metric')
    fig,ax=panels(1,3.6);front=read(R/'main_frontier_review/summary.json');rows=front['rows']
    for row in rows:
        selected=abs(row['detection_map50']-m['detection_map50'])<1e-10 and abs(row['segmentation_miou']-m['segmentation_miou'])<1e-10
        nondom=row['fixed_three_task_nondominated'];axis=ax[0];axis.scatter(row['segmentation_miou'],row['detection_map50'],s=180 if selected else 70,color=WINE if selected else TEAL if nondom else '#C4C9D0',marker='*'if selected else'o',zorder=4 if selected else 2)
        if nondom:axis.annotate(f"s{str(row['run_name'])[-2:]} e{row['epoch']}",(row['segmentation_miou'],row['detection_map50']),xytext=(6,-15 if row['epoch']==28 else 7),textcoords='offset points',fontsize=11)
    ax[0].set_xlabel('Foreground mIoU');ax[0].set_ylabel('Detection mAP50');ax[0].grid(alpha=.16);fig.subplots_adjust(left=.12,right=.92,top=.93,bottom=.20)
    finish(fig,'candidate_frontier',[R/'main_frontier_review/summary.json'],'A single checkpoint balances detection and segmentation','13 previously validated candidates; four non-dominated points; classifier AP=1 at those four; selected s44e28, no new search')
    fig,ax=panels(1,3.7);pr=read(R/'final_evaluation/detection_pr.json');palette=plt.get_cmap('tab10')
    for i,row in enumerate(pr):ax[0].step(row['PR']['recall'],row['PR']['precision'],where='post',color=palette(i),ls='-'if i<5 else'--',label=f"{SHORT[i]}  {row['AP50']:.3f}",lw=1.7)
    ax[0].set(xlim=(0,1.01),ylim=(0,1.02),xlabel='Recall',ylabel='Precision');ax[0].legend(loc='center left',bbox_to_anchor=(1.02,.5),fontsize=10);fig.subplots_adjust(left=.09,right=.72,top=.95,bottom=.18)
    finish(fig,'detection_pr',[R/'final_evaluation/detection_pr.json'],'Detection ranking is strong but class-dependent','IoU0.5; class AP in external legend; all saved PR points, no smoothing')
    h=pd.read_csv(ROOT/'outputs/research_20261205_yolojoint_loss312_s44/history.csv',encoding='utf-8-sig')
    fig,ax=panels(2,3.8)
    ax[0].plot(h.epoch,h.train_loss,color=BLUE,label='Train');ax[0].plot(h.epoch,h.val_loss,color=WINE,label='Validation');ax[0].set_title('Weighted joint loss')
    for field,label,c in [('train_classification','Classification',BLUE),('train_detection','Detection',WINE),('train_segmentation','Segmentation',TEAL)]:ax[1].plot(h.epoch,h[field],label=label,color=c)
    ax[1].set_title('Raw training task losses')
    for axis in ax:axis.set_xlabel('Epoch');axis.legend(loc='lower left',bbox_to_anchor=(0,1.07),ncol=2,fontsize=10);axis.grid(alpha=.15)
    finish(fig,'training_losses',[ROOT/'outputs/research_20261205_yolojoint_loss312_s44/history.csv'],'Full60-epoch logs show the learning trajectory','All raw epochs retained; no smoothing or replacement of the first-epoch AMP diagnostic')
    fig,ax=panels(3,3.4)
    for i,field in enumerate(['val_cls_mAP','val_det_mAP50','val_seg_mIoU']):ax[i].plot(h.epoch,h[field],color=[BLUE,WINE,TEAL][i],lw=1.8);ax[i].axvline(28,color=GRAY,ls='--');ax[i].set_title(LABELS[i]);ax[i].set_xlabel('Epoch');ax[i].grid(alpha=.15)
    finish(fig,'training_metrics',[ROOT/'outputs/research_20261205_yolojoint_loss312_s44/history.csv'],'Epoch28 is one complete checkpoint within a full60-epoch run','Raw GPU validation metrics; dashed selected epoch; final readout is reported separately')
    fig,ax=panels(3,3.5)
    for i,axis in enumerate(ax):
        for gi,g in enumerate(['none','rot90']):
            values=np.array(perf['groups'][g]['best'])[:,i];seeds=perf['groups'][g]['seeds']
            for si,(s,v)in enumerate(zip(seeds,values)):axis.scatter(gi+(si-1)*.07,v,s=70,marker=['o','s','^'][si],color=[BLUE,TEAL,GOLD][si],label=f'seed{s}'if gi==0 else None)
        axis.set_xticks([0,1],['None (n=3)','Rot90 (n=2)']);axis.set_title(LABELS[i]);axis.grid(axis='y',alpha=.15)
    fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3)
    finish(fig,'rotation_partial',[R/'performance_results/summary.json'],'Rotation has an incomplete replication record','Only42/43 are paired; control44 retained as unmatched; rot44 cancelled, not zero-filled')
    # Algorithm/workflow diagrams are declarative schematics, not measured outputs.
    from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
    fig=plt.figure(figsize=(11.6,3.6));axis=fig.add_axes([.01,.01,.98,.98]);axis.set(xlim=(0,12),ylim=(0,4));axis.axis('off')
    nodes=[(.1,2.5,'585 course images\nAligned task labels'),(3.0,2.5,'468 training images\nJoint optimization'),(6.1,2.5,'117 validation images\nCompare full checkpoints'),(9.1,2.5,'Freeze one model\nRecord weight SHA'),(9.1,.4,'65 hidden-test images\nExport3 JSON files')]
    for x,z,t in nodes:axis.add_patch(FancyBboxPatch((x,z),2.7,.95,boxstyle='round,pad=.03',facecolor='#EEF3F7',edgecolor=WINE if x>8 else BLUE,lw=1.5));axis.text(x+1.35,z+.475,t,ha='center',va='center',fontsize=12)
    for a0,a1 in [((2.8,3),(3,3)),((5.7,3),(6.1,3)),((8.8,3),(9.1,3)),((10.45,2.5),(10.45,1.38))]:axis.add_patch(FancyArrowPatch(a0,a1,arrowstyle='-|>',mutation_scale=18,color=WINE,lw=1.5))
    axis.text(.2,1.55,'25 completed runs; all best and last checkpoints independently re-evaluated',fontsize=12,color='#333333')
    axis.text(.2,.7,'Hidden-test labels never enter training, selection or calibration',fontsize=13,color=WINE)
    finish(fig,'evaluation_workflow',[R/'user_scope_stop_execution.json',ROOT/'artifacts/final_model_20261205_v2.json'],'Training, selection and hidden export have distinct roles','Schematic only; arrows reflect recorded workflow, not new execution')
    # Exact full source data retained independently of rendering.
    for src in [R/'final_evaluation/metrics.json',R/'loss_results/summary.json',R/'yolo_results/summary.json',R/'final_vs_old_bootstrap.json',R/'performance_results/summary.json',R/'main_frontier_review/summary.json']:
        name=src.parent.name+'_'+src.name;(OUT/name).write_bytes(src.read_bytes())
    (OUT/'figure_manifest.json').write_text(json.dumps({'status':'RENDERED_MACHINE_QA_PENDING_VISUAL_REVIEW','figures':manifest,'libraries':{'matplotlib':mpl.__version__,'pandas':pd.__version__},'skills':['scipilot-figure-skill','nature-figure'],'no_model_or_inference_execution':True},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'figures':len(manifest),'machine_failures':0,'output':str(OUT)}))

if __name__=='__main__':main()
