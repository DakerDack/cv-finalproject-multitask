"""Describe only the finished rotation runs; cancelled seeds never become zeros."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

KEYS=['classification_map','detection_map50','segmentation_miou']
LAST=['val_cls_mAP','val_det_mAP50','val_seg_mIoU']


def serial(value):
    if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
    if isinstance(value,list):return [serial(v) for v in value]
    return value.tolist() if isinstance(value,np.ndarray) else value


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    base=Path('research/20261205');rows=[]
    for phase in ['exploration','confirmation']:
        receipt=json.loads((base/('performance_'+phase)/'execution.json').read_text(encoding='utf-8'))
        assert receipt['status'] in ['COMPLETE','PARTIAL_USER_CANCELLED']
        rows.extend(r for r in receipt['results'] if not r['ema_decay'])
    groups={};flat=[]
    for name in ['none','rot90']:
        selected=sorted([r for r in rows if bool(r['rotation90'])==(name=='rot90')],key=lambda r:r['seed'])
        seeds=[r['seed'] for r in selected]
        assert seeds==([42,43,44] if name=='none' else [42,43])
        best=[];last=[]
        for row in selected:
            with (Path('outputs')/row['run_name']/'history.csv').open(encoding='utf-8-sig') as f:h=list(csv.DictReader(f))
            assert len(h)==24 and [int(r['epoch']) for r in h]==list(range(1,25)) and row['exit_code']==0
            b=[row['best_metrics'][k] for k in KEYS];l=[float(row['last_metrics'][k]) for k in LAST]
            best.append(b);last.append(l)
            flat.append({'run_name':row['run_name'],'group':name,'seed':row['seed'],
                         'epochs':24,**dict(zip(('best_'+k for k in KEYS),b)),**dict(zip(('last_'+k for k in KEYS),l))})
        b=np.asarray(best);l=np.asarray(last)
        groups[name]={'seeds':seeds,'n':len(seeds),'best':b,'last':l,'best_mean':b.mean(0),'last_mean':l.mean(0),
                      'best_sample_sd':b.std(0,ddof=1),'last_sample_sd':l.std(0,ddof=1)}
    paired_seeds=sorted(set(groups['none']['seeds'])&set(groups['rot90']['seeds']))
    effects={}
    for point in ['best','last']:
        delta=np.asarray([groups['rot90'][point][groups['rot90']['seeds'].index(seed)]-
                          groups['none'][point][groups['none']['seeds'].index(seed)] for seed in paired_seeds])
        effects[point]={'each_seed':delta,'mean':delta.mean(0),'sample_sd':delta.std(0,ddof=1)}
    report={'status':'DESCRIPTIVE_PARTIAL_USER_CANCELLED','metrics_order':KEYS,'groups':groups,
            'paired_seeds':paired_seeds,'paired_n':len(paired_seeds),'paired_candidate_minus_control':effects,'runs':flat,
            'cancelled_not_run':['research_20261205_perf_rot90_s44'],
            'limitations':'User stopped future training. None has 3 completed seeds, rot90 has 2; matched differences use only seeds42/43. Extra completed control44 retained, never treated as a matched candidate. GPU raw best and fixed24, no p-values or hidden test claims.'}
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(serial(report),indent=2),encoding='utf-8')
    with (args.output/'runs.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    lines=['# 旋转对照：用户终止未开始项后的实际结果','','对照n=3、rot90 n=2；配对差值只用共同seed42/43，不补齐计划、不填零。','',
           '|配方|n|取点|分类|检测|分割|','|---|---|---|---|---|---|']
    for name,g in groups.items():
        for point in ['best','last']:
            lines.append('|'+name+f'|{g["n"]}|{point}|'+'|'.join(f'{m:.6f} ± {s:.6f}' for m,s in zip(g[point+'_mean'],g[point+'_sample_sd']))+'|')
    lines+=['',report['limitations']]
    (args.output/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Summarized actual runs only:',len(flat),'paired n=',len(paired_seeds))


if __name__=='__main__':main()
