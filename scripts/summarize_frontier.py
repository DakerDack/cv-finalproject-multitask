"""Report all completed finite candidates and their full-model task tradeoffs."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KEYS=['classification_map','detection_map50','segmentation_miou']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--execution',type=Path,required=True)
    p.add_argument('--reference-evaluation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    study=json.loads(args.execution.read_text(encoding='utf-8'))
    reference=json.loads((args.reference_evaluation/'metrics.json').read_text(encoding='utf-8'))
    assert study['status']=='COMPLETE' and reference['validation_images']==117
    rows=[]
    for index,row in enumerate(study['candidates'],1):
        item={'candidate_id':index,'run_name':row['run_name'],'epoch':row['epoch'],'status':row['status']}
        if row['status']=='COMPLETE':
            metrics=json.loads((Path(row['evaluation'])/'metrics.json').read_text(encoding='utf-8'))
            assert metrics['validation_images']==metrics['backbone_forward_calls']==117 and metrics['test_data_used'] in [False,0]
            assert metrics['checkpoint_sha256']==row['checkpoint_sha256']
            assert all(abs(metrics[k]-row['fixed_metrics'][k])<1e-12 for k in KEYS)
            item.update(**row['fixed_metrics'],evaluation=row['evaluation'],checkpoint=row['checkpoint'],source=row['source'])
            item['minus_reference']={k:metrics[k]-reference[k] for k in KEYS}
        rows.append(item)
    completed=[r for r in rows if r['status']=='COMPLETE']
    for row in completed:
        row['fixed_three_task_nondominated']=not any(all(other[k]>=row[k] for k in KEYS) and any(other[k]>row[k] for k in KEYS) for other in completed)
        row['all_tasks_at_least_reference']=all(row[k]>=reference[k]-1e-12 for k in KEYS)
    args.output.mkdir(parents=True,exist_ok=False)
    summary={'source_execution':str(args.execution),'candidate_definition':study['candidate_definition'],
             'reference_evaluation':str(args.reference_evaluation),'reference':{k:reference[k] for k in KEYS},
             'rows':rows,'nondominated_ids':[r['candidate_id'] for r in completed if r['fixed_three_task_nondominated']],
             'not_final_selection':True,'limitations':'All same already-used development set. Finite saved raw-frontier/mean-best candidates, not an exhaustive search of all models or inference settings. Three-seed study summaries remain separate. No hidden test data.'}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    lines=['# 完整单模型候选复核（尚非最终冻结）','','固定640/beta.75/alpha0/delta1/gamma1/T1；每行一个真实checkpoint、117图、一次共享前向。',
           '', '|ID|run / epoch|分类|检测|分割|固定三任务非支配|', '|---|---|---|---|---|---|']
    for row in rows:
        values=[f'{row[k]:.6f}' for k in KEYS] if row['status']=='COMPLETE' else [row['status']]*3
        lines.append('|'+str(row['candidate_id'])+'|'+row['run_name']+f' / {row["epoch"]}|'+'|'.join(values)+f'|{row.get("fixed_three_task_nondominated","NOT_EVALUATED")}|')
    lines+=['',summary['limitations'],'','新训练门槛、复验和最终候选仍需按协议结束；不把检测或分割单项最高点拼接为一个模型。']
    (args.output/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (args.output/'candidates.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['candidate_id','run_name','epoch',*KEYS,'fixed_three_task_nondominated','all_tasks_at_least_reference']
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    fig,ax=plt.subplots(figsize=(6.2,3.5))
    ax.scatter([r[KEYS[1]] for r in completed],[r[KEYS[2]] for r in completed],color='#a4aab0',s=30,label='Evaluated candidates')
    frontier=[r for r in completed if r['fixed_three_task_nondominated']]
    ax.scatter([r[KEYS[1]] for r in frontier],[r[KEYS[2]] for r in frontier],facecolors='none',edgecolors='#cc6f21',s=90,label='Three-task nondominated')
    for row in frontier:
        ax.annotate(f'ID {row["candidate_id"]}',(row[KEYS[1]],row[KEYS[2]]),xytext=(6,-10),textcoords='offset points',fontsize=8)
    ax.scatter(reference[KEYS[1]],reference[KEYS[2]],marker='*',s=130,color='#286eae',label='Reference checkpoint')
    ax.set_xlabel('Detection mAP@0.5');ax.set_ylabel('Foreground mIoU');ax.grid(alpha=.2)
    ax.margins(.12);ax.legend(fontsize=8,loc='lower left');fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(args.output/('fixed_candidate_frontier.'+ext),dpi=220)
    plt.close(fig)
    print(json.dumps({'evaluated':len(completed),'nondominated_ids':summary['nondominated_ids'],'all_at_least_reference':[r['candidate_id'] for r in completed if r['all_tasks_at_least_reference']]}))


if __name__=='__main__':main()
