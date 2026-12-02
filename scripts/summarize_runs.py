"""Summarize completed and ongoing joint runs; never selects using test data."""
import argparse,csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('artifacts/experiment_comparison'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    records=[];fig,axes=plt.subplots(1,3,figsize=(12,4))
    keys=['val_cls_mAP','val_det_mAP50','val_seg_mIoU']
    titles=['Classification Macro-mAP','Detection AP50','Foreground mIoU']
    aliases={'joint_center_baseline_60_v1':('A','Center384'),'joint_fcos_p2_60_v1':('B','FCOS384'),
             'joint_fcos_512_balanced_flip_v1':('C','FCOS512'),'joint_fcos_640_refine_v1':('D','FCOS640')}
    for run in sorted(Path('outputs').glob('joint_*'),key=lambda p:aliases.get(p.name,('Z',p.name))[0]):
        if not (run/'history.csv').is_file():continue
        config=json.loads((run/'config.json').read_text(encoding='utf-8'))
        with (run/'history.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        if not rows:continue
        best=max(rows,key=lambda r:float(r['val_mean_score']))
        alias,short=aliases.get(run.name,('?',run.name))
        record={'run':run.name,'plot_alias':alias,'plot_name':short,'configuration':config,'epochs_observed':int(rows[-1]['epoch']),
                'status':'COMPLETE' if int(rows[-1]['epoch'])==config['epochs'] else 'RUNNING',
                'best_epoch_by_internal_mean':int(best['epoch']),
                **{k:float(best[k]) for k in keys},
                'wall_epoch_seconds_sum':sum(float(r['elapsed_seconds']) for r in rows),
                'peak_gpu_mb':max(float(r['peak_gpu_mb']) for r in rows),
                'checkpoint':str((run/'best_joint.pt').resolve())}
        records.append(record)
        for ax,key in zip(axes,keys):ax.plot([int(r['epoch']) for r in rows],[float(r[key]) for r in rows],label=f'{alias}: {short}')
    for ax,title in zip(axes,titles):
        ax.set(title=title,xlabel='Epoch',ylim=(0,1));ax.grid(alpha=.2);ax.tick_params(labelsize=12)
        ax.title.set_fontsize(13);ax.xaxis.label.set_fontsize(14)
    if records:fig.legend(*axes[0].get_legend_handles_labels(),fontsize=14,loc='lower center',ncol=4)
    fig.tight_layout(rect=(0,.16,1,1));fig.savefig(args.output/'comparison.png',dpi=180);plt.close(fig)
    (args.output/'runs.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 固定验证集联合模型对照','',
           '仅包含真实训练日志。内部三指标算术平均用于保存候选权重，不是教师规定评分公式；最终须检查逐类短板及多任务权衡。',
           '并行训练运行时间受GPU竞争影响，不能据此公平比较架构速度。', '',
           '| Run | 状态 | 轮数 | best轮 | 分类Macro-mAP | 检测AP50 | 前景mIoU |','|---|---|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {r['run']} | {r['status']} | {r['epochs_observed']} | {r['best_epoch_by_internal_mean']} | {r[keys[0]]:.6f} | {r[keys[1]]:.6f} | {r[keys[2]]:.6f} |")
    (args.output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))

if __name__=='__main__':main()
