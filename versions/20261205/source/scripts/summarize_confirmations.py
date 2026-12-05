"""Paired three-seed descriptions for the registered shared-model studies."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KEYS = ['classification_map', 'detection_map50', 'segmentation_miou']
LAST = ['val_cls_mAP', 'val_det_mAP50', 'val_seg_mIoU']


def serial(value):
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    return value.tolist() if isinstance(value, np.ndarray) else value


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--study', choices=['yolo', 'performance'], required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    base = Path('research/20261205')
    rows = []
    for phase in ['exploration', 'confirmation']:
        receipt = json.loads((base/(args.study+'_'+phase)/'execution.json').read_text(encoding='utf-8'))
        assert receipt['status'] == 'COMPLETE', 'Do not summarize unfinished repeated studies'
        rows.extend(receipt['results'])
    if args.study == 'yolo':
        names = ['111', '312']
        group = lambda r: ''.join(map(str, r['weights']))
    else:
        names = ['none', 'rot90']
        rows = [r for r in rows if not r['ema_decay']]
        group = lambda r: 'rot90' if r['rotation90'] else 'none'
    groups = {}; flat = []
    for name in names:
        selected = sorted([r for r in rows if group(r) == name], key=lambda r: r['seed'])
        assert [r['seed'] for r in selected] == [42, 43, 44]
        assert all(r['exit_code'] == 0 for r in selected)
        best = np.array([[r['best_metrics'][k] for k in KEYS] for r in selected])
        last = np.array([[float(r['last_metrics'][k]) for k in LAST] for r in selected])
        per_class = np.array([[r['best_metrics']['class_AP'], r['best_metrics']['detection_AP50'],
                               r['best_metrics']['segmentation']['class_iou']] for r in selected])
        groups[name] = {'best': best, 'last': last, 'best_mean': best.mean(0), 'best_sample_sd': best.std(0, ddof=1),
                        'last_mean': last.mean(0), 'last_sample_sd': last.std(0, ddof=1),
                        'per_class_best': per_class, 'per_class_best_mean': per_class.mean(0),
                        'per_class_best_sample_sd': per_class.std(0, ddof=1)}
        for row in selected:
            with (Path('outputs')/row['run_name']/'history.csv').open(encoding='utf-8-sig') as f:
                history = list(csv.DictReader(f))
            assert len(history) == row['epochs'] and int(history[-1]['epoch']) == row['epochs']
            chosen = max(history, key=lambda r: float(r['val_mean_score']))
            flat.append({'run_name': row['run_name'], 'group': name, 'seed': row['seed'], 'epochs': row['epochs'],
                         'best_epoch': int(chosen['epoch']), 'checkpoint_sha256': row['checkpoint_sha256'],
                         **{'best_'+k: row['best_metrics'][k] for k in KEYS},
                         **{'last_'+k: float(row['last_metrics'][v]) for k, v in zip(KEYS, LAST)}})
    differences = {point: groups[names[1]][point]-groups[names[0]][point] for point in ['best', 'last']}
    report = {'status': 'COMPLETE_THREE_PAIRED_SEEDS_DESCRIPTIVE', 'study': args.study, 'seeds': [42, 43, 44],
              'metrics_order': KEYS, 'groups': groups,
              'paired_candidate_minus_control': {point: {'each_seed': delta, 'mean': delta.mean(0),
                   'sample_sd': delta.std(0, ddof=1)} for point, delta in differences.items()}, 'runs': flat,
              'limitations': 'Three conditional fine-tuning seeds share the same historical course initializer and already-used development validation. Best is one checkpoint chosen by internal three-task mean, not three task peaks. Also report fixed last epoch. GPU logs, not mixed CPU/GPU best values. No confirmatory p-values or new independent test.'}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(serial(report), indent=2), encoding='utf-8')
    with (args.output/'runs.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    lines = ['# '+args.study+' 三种子配对复验', '',
             '每次预定完整预算均已实际完成。下表mean±sample SD(ddof=1)，三种子条件微调，不作普遍最优或强显著性结论。', '',
             '|配方|选择点|分类Macro-mAP|检测mAP50|前景mIoU|', '|---|---|---|---|---|']
    for name, data in groups.items():
        for point in ['best', 'last']:
            lines.append('|'+name+'|'+point+'|'+'|'.join(f'{m:.6f} ± {s:.6f}' for m, s in zip(data[point+'_mean'], data[point+'_sample_sd']))+'|')
    lines += ['', '## 配对差值：'+names[1]+'减'+names[0], '', '|选择点|分类|检测|分割|', '|---|---|---|---|']
    for point, delta in differences.items():
        lines.append('|'+point+'|'+'|'.join(f'{m:+.6f} ± {s:.6f}' for m, s in zip(delta.mean(0), delta.std(0, ddof=1)))+'|')
    lines += ['', report['limitations']]
    (args.output/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for j, ax in enumerate(axes):
        for i, seed in enumerate([42, 43, 44]):
            ax.plot([0, 1], [groups[name]['last'][i, j] for name in names], 'o-', label=f'seed {seed}')
        ax.set_xticks([0, 1], names); ax.set_title(KEYS[j]); ax.set_ylabel('Fixed final epoch'); ax.grid(alpha=.2)
    axes[0].legend(); fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(args.output/('paired_final_epoch.'+suffix), dpi=180)
    plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
