"""Export report diagrams of the actual shared model, not simulated UI images."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams['pdf.fonttype'] = 42

    def box(ax, x, y, w, h, text, color='#edf2f7', size=18):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.015',
                                   linewidth=1, edgecolor='#526373', facecolor=color))
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontproperties=font, fontsize=size)

    def arrow(ax, a, b, dashed=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=13,
                                    linewidth=1.25, linestyle='--' if dashed else '-', color='#425769'))

    def save(fig, name):
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(args.output/(name+'.'+ext), dpi=200, bbox_inches='tight')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6.2)); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    ax.text(.5, .98, '一个共享特征网络，三个任务共同优化', ha='center', fontproperties=font, fontsize=22)
    box(ax, .02, .48, .15, .17, 'RGB图像\n640 × 640')
    box(ax, .23, .35, .23, .42, 'YOLO11s共享特征\n主干与颈部可训练\n同一前向产生\nC2 / P3 / P4 / P5', '#e1eaf5', 19)
    heads = [(.76, 'P3 / P4 / P5 → 独立MIL塔\n空间及尺度最大池化\n10类图像BCE'),
             (.47, 'P3 / P4 / P5 → 检测头\nTaskAligned分配\nCIoU + BCE + DFL'),
             (.18, 'C2 + 上采样P3 → 分割头\n256 → 96 → 64 → 11\n加权CE + 前景Dice')]
    arrow(ax, (.17, .565), (.23, .565))
    for y, text in heads:
        box(ax, .56, y, .4, .18, text, '#f1f5f0', 18)
        arrow(ax, (.46, .56), (.56, y+.09))
    box(ax, .035, .08, .45, .13, 'L = λc L图像 + λd L检测 + λs L分割\n同一optimizer联合更新共享参数', '#fbf2df', 17)
    arrow(ax, (.26, .21), (.35, .35), True)
    ax.text(.51, .015, '9,892,503参数；DFL积分常量保持固定',
            ha='center', fontproperties=font, fontsize=17)
    save(fig, 'shared_yolo_training')

    fig, ax = plt.subplots(figsize=(12, 5.8)); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    ax.text(.5, .98, '同一checkpoint、一次共享前向的有限推理协同', ha='center', fontproperties=font, fontsize=22)
    box(ax, .02, .74, .25, .16, '独立MIL图像logit\nz_MIL')
    box(ax, .02, .43, .25, .16, '检测完整分类logit\n及解码框')
    box(ax, .02, .12, .25, .16, '11类像素logit\nz_seg')
    box(ax, .43, .73, .54, .18, '(1−β) z_MIL + β max(z_det_class)\nβ=.75，独立图像头贡献25%\nsigmoid → 10类图像分数', '#f1f5f0', 18)
    box(ax, .43, .43, .54, .16, '原始检测分数 → NMS0.6 → 最多300框\nfloor0.001，图像先验α=0', '#f1f5f0', 18)
    box(ax, .43, .09, .54, .20, '前景加 γ log(p_MIL)，背景加δ\np_MIL=clamp(sigmoid(z_MIL),1e−6,1)\nγ=1、δ=1 → 11类argmax', '#f1f5f0', 18)
    arrow(ax, (.27, .82), (.43, .82))
    arrow(ax, (.27, .51), (.43, .51))
    arrow(ax, (.27, .20), (.43, .20))
    arrow(ax, (.27, .51), (.43, .78), True)
    arrow(ax, (.27, .79), (.43, .25), True)
    ax.text(.5, .015, '在开发集固定设置；原始网络成绩单列',
            ha='center', fontproperties=font, fontsize=17)
    save(fig, 'shared_yolo_inference')
    (args.output/'provenance.json').write_text(json.dumps({'generated_utc': datetime.now(timezone.utc).isoformat(),
        'source': 'src/yolo_joint.py and src/yolo_postprocess.py', 'type': 'Code-drawn architecture diagram',
        'not_UI_screenshot_or_experiment_result': True}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
