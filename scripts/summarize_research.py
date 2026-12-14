"""Descriptive paired-seed 2x2 loss ablation; no unsupported significance claims."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--execution', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    execution = json.loads(args.execution.read_text(encoding='utf-8'))
    assert execution['status'] == 'COMPLETE', 'No final conclusions from partial experiments'
    results = execution['results']
    assert len(results) == 12 and all(r['exit_code'] == 0 for r in results)
    args.output.mkdir(parents=True, exist_ok=False)
    groups = {}
    keys = ['classification_map', 'detection_map50', 'segmentation_miou']
    last_keys = ['val_cls_mAP', 'val_det_mAP50', 'val_seg_mIoU']
    for code in ['111', '112', '311', '312']:
        rows = sorted([r for r in results if ''.join(map(str, r['weights'])) == code], key=lambda r: r['seed'])
        assert [r['seed'] for r in rows] == [42, 43, 44]
        best = np.array([[r['best_metrics'][k] for k in keys] for r in rows])
        last = np.array([[float(r['last_metrics'][k]) for k in last_keys] for r in rows])
        groups[code] = {'seeds': [42, 43, 44], 'best': best, 'last': last,
                        'best_mean': best.mean(0), 'best_sample_sd': best.std(0, ddof=1),
                        'last_mean': last.mean(0), 'last_sample_sd': last.std(0, ddof=1),
                        'total_seconds': sum(r['total_epoch_seconds'] for r in rows)}
    effects = {}
    for point in ['best', 'last']:
        g = {k: v[point] for k, v in groups.items()}
        for name, value in {
            'classification_3_vs_1': ((g['311']-g['111'])+(g['312']-g['112']))/2,
            'segmentation_2_vs_1': ((g['112']-g['111'])+(g['312']-g['311']))/2,
            'interaction_difference_of_differences': g['312']-g['311']-g['112']+g['111'],
            '312_minus_111': g['312']-g['111']}.items():
            effects[f'{point}_{name}'] = {'paired_seed_differences': value.tolist(),
                'mean': value.mean(0).tolist(), 'sample_sd': value.std(0, ddof=1).tolist()}
    report = {'status': 'COMPLETE_DESCRIPTIVE_ONLY', 'metrics_order': keys,
              'n_seeds': 3, 'groups': {k: {n: v.tolist() if isinstance(v, np.ndarray) else v for n, v in row.items()} for k, row in groups.items()},
              'paired_factorial_effects': effects,
              'limitations': 'All seeds share the same previously trained initialization and development validation images. Variation is conditional fine-tuning randomness; no independent test, no claim of global optimality, causal conclusions restricted to this controlled recipe. Fixed-last CSV has six decimals; best metrics use stored full precision.'}
    (args.output/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    text = ['# 同条件损失权重2×2实验', '', '12次完整GPU联合微调；种子42/43/44、相同初始化/512/24轮/增强/优化器。下表均为验证值。mean±sample SD，不作三种子强显著性主张。', '',
            '|权重|选择点|分类Macro-mAP|检测mAP50|前景mIoU|', '|---|---|---|---|---|']
    for code, row in groups.items():
        for label, point in [('固定末轮24', 'last'), ('内部均值选best', 'best')]:
            text.append(f'|{code}|{label}|'+'|'.join(f'{m:.6f} ± {s:.6f}' for m, s in zip(row[point+'_mean'], row[point+'_sample_sd']))+'|')
    text += ['', '## 配对因素效应', '', '每个因素效应对另一因素的两个水平取平均，交互为差中之差；正值表示提高对应指标。', '',
             '|选择点与效应|分类差值|检测差值|分割差值|', '|---|---|---|---|']
    for name, row in effects.items():
        text.append('|'+name+'|'+'|'.join(f'{v:+.6f}' for v in row['mean'])+'|')
    text += ['', '这是固定共享初始化下的微调对照；不能泛化成所有架构最优权重，也不能把三个任务各自不同checkpoint的最高分拼成一个模型成绩。', '', report['limitations']]
    (args.output/'RESULTS.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for j, ax in enumerate(axes):
        for seed in range(3):
            ax.plot(range(4), [groups[c]['last'][seed, j] for c in groups], 'o-', alpha=.5, label=f'seed {42+seed}')
        ax.set_xticks(range(4), list(groups)); ax.set_title(keys[j]); ax.set_ylabel('Fixed epoch 24'); ax.grid(alpha=.2)
    axes[0].legend(); fig.tight_layout(); fig.savefig(args.output/'paired_last_epoch.png', dpi=180); plt.close(fig)
    print('\n'.join(text[:15]))


if __name__ == '__main__':
    main()
