"""Native editable PPTX from measured validation evidence; no synthetic UI assets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from PIL import Image

from build_report import ROOT, CLASSES, experiment_rows, fmt, read_json

NAVY = RGBColor(24, 48, 77)
BLUE = RGBColor(32, 98, 174)
GRAY = RGBColor(79, 92, 110)
PALE = RGBColor(239, 244, 250)


class Deck:
    def __init__(self):
        self.deck = Presentation()
        self.deck.slide_width = Inches(13.3333)
        self.deck.slide_height = Inches(7.5)

    def text(self, slide, value, x, y, w, h, size=22, bold=False, color=NAVY):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = 0
        frame.margin_top = frame.margin_bottom = 0
        for i, line in enumerate(str(value).split('\n')):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text = line
            p.font.name = 'Microsoft YaHei'
            p.font.size = Pt(size)
            p.font.bold = bold
            p.font.color.rgb = color
            p.space_after = Pt(12)
        return box

    def slide(self, title, note=''):
        slide = self.deck.slides.add_slide(self.deck.slide_layouts[6])
        self.text(slide, title, .65, .4, 12, .65, 30, True)
        self.text(slide, f'{len(self.deck.slides):02d}  计算机视觉期末课程设计', .65, 7.08, 9, .24, 10, color=GRAY)
        if note:
            slide.notes_slide.notes_text_frame.text = note
        return slide

    def image(self, slide, path, x=.65, y=1.35, w=12.0, h=5.45):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'Real slide evidence missing: {path}')
        with Image.open(path) as image:
            width, height = image.size
        scale = min(w/width, h/height)
        iw, ih = width*scale, height*scale
        slide.shapes.add_picture(str(path), Inches(x+(w-iw)/2), Inches(y+(h-ih)/2),
                                  width=Inches(iw), height=Inches(ih))

    def table(self, slide, headers, rows, x=.65, y=1.5, w=12, h=4.6, sizes=None, font_size=18):
        table = slide.shapes.add_table(len(rows)+1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h)).table
        if sizes:
            for column, size in zip(table.columns, sizes):
                column.width = Inches(size)
        for i, row in enumerate([headers]+rows):
            for j, value in enumerate(row):
                cell = table.cell(i, j)
                cell.text = str(value)
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY if i == 0 else (PALE if i % 2 else RGBColor(255, 255, 255))
                for p in cell.text_frame.paragraphs:
                    p.font.name = 'Microsoft YaHei'
                    p.font.size = Pt(font_size)
                    p.font.bold = i == 0
                    p.font.color.rgb = RGBColor(255, 255, 255) if i == 0 else NAVY
        return table

    def box(self, slide, text, x, y, w, h):
        shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = PALE
        shape.line.color.rgb = BLUE
        self.text(slide, text, x+.15, y+.2, w-.3, h-.25, 19)

    def connector(self, slide, start, end):
        line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(start[0]), Inches(start[1]),
                                           Inches(end[0]), Inches(end[1]))
        line.line.color.rgb = BLUE
        line.line.width = Pt(2)


def build(args):
    metrics = read_json(args.evaluation / 'metrics.json')
    config = metrics['config']
    audit = read_json(ROOT / 'artifacts/data_audit_20261126_v2.json')
    runs = read_json(args.comparison) if args.comparison.exists() else []
    experiments = experiment_rows([ROOT / 'outputs' / row['run'] for row in runs])
    deck = Deck()
    slide = deck.slide('统一多任务遥感图像分析', f'验证证据：{args.evaluation}/metrics.json。组号及成员资料待用户确认。')
    deck.text(slide, '共享骨干上的分类  检测  语义分割', .65, 1.75, 11.6, 1.0, 32, True)
    deck.text(slide, '一次输入  一次共享前向  三种原图结果', .65, 3.0, 11.5, .7, 26, color=GRAY)
    deck.text(slide, f'固定验证集117张 · 最终联合权重epoch {metrics["checkpoint_epoch"]}\n组号及成员资料待确认', .65, 4.55, 11.5, 1.0, 22)
    slide = deck.slide('数据划分与标注对齐', '来源：教师指导书第2页、artifacts/data_audit_20261126_v2.json、artifacts/split_manifest.json。')
    deck.text(slide, '585张有标注图像 → 468训练 / 117验证\n65张隐藏测试图像仅用于最终导出', .65, 1.4, 11.7, 1.0, 24)
    chart_data = CategoryChartData()
    chart_data.categories = CLASSES
    chart_data.add_series('训练目标数', [audit['class_distribution']['train'][n]['instances'] for n in CLASSES])
    chart_data.add_series('验证目标数', [audit['class_distribution']['val'][n]['instances'] for n in CLASSES])
    chart = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(.65), Inches(2.7), Inches(11.8), Inches(3.9), chart_data).chart
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.RIGHT
    chart.category_axis.tick_labels.font.size = Pt(12)
    chart.value_axis.tick_labels.font.size = Pt(12)
    slide = deck.slide('同一可训练骨干与三任务分支', '代码：src/model.py、src/fcos.py。参考ResNet、FPN、FCOS论文，已核对来源见artifacts/references_verified.json。FCOS预测塔和损失复用torchvision v0.26.0：https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/detection/fcos.py；未加载预训练FCOS检测器。本图为可编辑原生对象。')
    deck.box(slide, 'RGB\nletterbox', .65, 3.0, 1.7, 1.4)
    deck.box(slide, '共享ResNet18\nC2/C3/C4/C5\nImageNet初始化', 3.0, 2.7, 2.5, 2.0)
    deck.box(slide, '分类\nGAP + Linear\n10类独立分数', 6.5, 1.4, 2.6, 1.7)
    deck.box(slide, '共享FPN\nP2/P3/P4/P5', 6.5, 3.7, 2.6, 1.5)
    deck.box(slide, '检测\nFCOS + 中心度\n类别 + ltrb', 10.0, 2.4, 2.6, 1.7)
    deck.box(slide, '分割\nP3 + C2跳连\n11类像素输出', 10.0, 4.6, 2.6, 1.7)
    for start, end in [((2.35,3.7),(3.,3.7)),((5.5,3.2),(6.5,2.3)),((5.5,4.0),(6.5,4.4)),
                       ((9.1,4.1),(10.,3.3)),((9.1,4.8),(10.,5.2))]:
        deck.connector(slide,start,end)
    deck.text(slide, '三个任务的联合损失共同更新同一套骨干参数', .65, 6.35, 11.5, .4, 20, True)
    slide = deck.slide('联合损失与真实训练设置', '损失公式以src/losses.py和src/fcos.py为准，数值来自最终checkpoint config。实际执行torchvision 0.26.0；在线stable ResNet18文档当前为0.29，本机版本与源码为执行依据。')
    deck.text(slide, f'L = {config["cls_weight"]} Lcls + {config["det_weight"]} Ldet + {config["seg_weight"]} Lseg', .65, 1.4, 12, .7, 30, True)
    deck.text(slide, '分类：多标签BCE\n检测：Focal + GIoU + 中心度BCE\n分割：加权像素CE + 前景Dice', .65, 2.5, 6.0, 2.7, 24)
    deck.table(slide, ['训练项', '真实配置'], [['输入 / Batch', f'{config["imgsz"]} / {config["batch_size"]}'],
               ['种子 / Epoch', f'{config["seed"]} / {config["epochs"]}'], ['AdamW初始LR', config['lr']],
               ['调度 / 数值', 'Cosine / CUDA AMP']], x=7., y=2.4, w=5.5, h=3.5, sizes=[2.3,3.2], font_size=19)
    if config.get('init_from'):
        deck.text(slide, '从上游联合best权重初始化；本阶段重建AdamW，非优化器resume', .65, 6.3, 12, .4, 18, color=GRAY)
        slide.notes_slide.notes_text_frame.text += (f'\n本阶段init_from={config["init_from"]}；initial_checkpoint_sha256={config.get("initial_checkpoint_sha256")}'
            f'；augment={config.get("augment",False)}；seed={config["seed"]}。最终采用本阶段epoch {metrics["checkpoint_epoch"]}，不得把各阶段计划轮数相加声称连续训练全部轮次。')
    slide = deck.slide('真实训练与验证曲线', '图来自最终run history.csv；只在固定验证集选择联合checkpoint。')
    deck.image(slide, args.evaluation / 'training_curves.png')
    slide = deck.slide('联合模型实验对照', '每个实验的实际轮数如表；整套检测头改动不构成单因素消融。内部三指标均值不是教师评分公式。')
    rows = [[x['run'].replace('joint_',''), f'{x["actual_epochs"]}/{x["planned_epochs"]}',
             fmt(x['metrics']['classification_map']), fmt(x['metrics']['detection_map50']), fmt(x['metrics']['segmentation_miou'])] for x in experiments]
    deck.table(slide, ['联合版本','实跑/计划','分类mAP','检测AP50','分割mIoU'], rows, y=1.7,
               h=min(4.4,.7*(len(rows)+1)), sizes=[4.2,1.5,2.1,2.1,2.1],font_size=17)
    deck.text(slide, '同一固定验证划分；小目标正样本覆盖、检测损失与多尺度头共同改进\n分别检查三项指标与弱类，不能用一个任务崩溃换取其他任务分数', .65, 5.8, 11.9, .8, 20, color=GRAY)
    slide = deck.slide('最终单一权重的独立验证', f'117图；权重SHA256={metrics["checkpoint_sha256"]}。隐藏测试成绩未知。')
    for x,title,key in [(0.65,'分类 Macro-mAP','classification_map'),(4.9,'检测 mAP@0.5','detection_map50'),(9.0,'前景 mIoU','segmentation_miou')]:
        deck.text(slide,title,x,2.2,3.8,.6,22)
        deck.text(slide,fmt(metrics[key],4),x,3.1,3.8,1.2,48,True,BLUE)
    deck.text(slide,'检测：同图同类一对一匹配 · IoU≥0.5 · 101点AP\n分割：原图分辨率 · 全验证集逐类累计交并集 · 不含背景',.65,5.25,12,1.0,21,color=GRAY)
    temperature = float(config.get('classification_temperature', 1.0))
    scaling_path = ROOT / 'artifacts/evaluation_selected_raw/classification_calibration.json'
    if temperature != 1.0 and scaling_path.exists():
        scaling = read_json(scaling_path)
        original, selected = scaling['uncalibrated'], scaling['selection']
        slide = deck.slide('分类三位小数输出的分数缩放', '证据：artifacts/evaluation_selected_raw/classification_calibration.json；artifacts/final_model/weights_identity.json。仅后处理配置改变，所有训练张量保持不变；不是概率校准改善或新的训练收益。')
        deck.text(slide, f'p = sigmoid(logit / T)   T = {temperature:g}', .65, 1.4, 12, .65, 28, True)
        deck.table(slide, ['设置', '连续Macro-AP', '三位小数AP', '二元NLL'],
                   [[f'T={row["temperature"]:g}', fmt(row['classification_map'], 6), fmt(row['rounded_3dp_map'], 6), fmt(row['binary_NLL'], 6)]
                    for row in [original, selected]], y=2.5, h=1.7, sizes=[2.2, 3.2, 3.2, 3.4], font_size=21)
        deck.text(slide, '固定验证集选择：先保连续AP，再优化3位小数AP，NLL仅用于并列破同分\nNLL变差，不能称为概率更准；连续0.5判定及检测/分割不变', .65, 4.8, 12, 1.4, 22)
    previous_metrics = ROOT / 'artifacts/evaluation_fcos512/metrics.json'
    if config.get('imgsz') == 640 and previous_metrics.exists():
        previous = read_json(previous_metrics)
        slide = deck.slide('最终640候选的三任务取舍', '同一固定验证集；640联合微调从上游512 best初始化，并非严格单因素分辨率消融。')
        deck.table(slide, ['候选', '分类mAP', '检测AP50', '分割mIoU'],
                   [[name, *[fmt(record[key], 6) for key in ('classification_map', 'detection_map50', 'segmentation_miou')]]
                    for name, record in [('512候选', previous), ('640最终候选', metrics)]], y=1.7, h=1.8,
                   sizes=[3.3, 2.9, 2.9, 2.9], font_size=23)
        deck.text(slide, '检测提升伴随分类与分割的小幅取舍\n最终选择强调检测短板，同时保留三任务完整评价；不声称640全面更优', .65, 4.6, 12, 1.4, 25)
    slide = deck.slide('逐类性能与短板', '逐类AP、IoU数据直接读取独立评估metrics.json；图表可编辑。')
    chart_data = CategoryChartData()
    chart_data.categories = CLASSES
    chart_data.add_series('分类AP',[x['AP'] for x in metrics['classification']])
    chart_data.add_series('检测AP50',[x['AP50'] for x in metrics['detection']])
    chart_data.add_series('分割IoU',[x['IoU'] for x in metrics['segmentation']])
    chart = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(.65), Inches(1.45), Inches(12), Inches(4.9), chart_data).chart
    chart.has_legend = False
    series_colors = [RGBColor(32, 98, 174), RGBColor(225, 117, 53), RGBColor(39, 150, 94)]
    for series, color in zip(chart.series, series_colors):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = color
    for x, label, color in zip([3.3, 6.2, 9.1], ['分类AP', '检测AP50', '分割IoU'], series_colors):
        marker = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE,
            Inches(x), Inches(6.58), Inches(.18), Inches(.18))
        marker.fill.solid()
        marker.fill.fore_color.rgb = color
        marker.line.fill.background()
        deck.text(slide, label, x+.3, 6.5, 2.2, .36, 16)
    chart.category_axis.tick_labels.font.size = Pt(13)
    chart.value_axis.maximum_scale = 1
    chart.value_axis.tick_labels.font.size = Pt(13)
    slide = deck.slide('分类与检测PR曲线', '分类阈值0.5、检测统计阈值0.25；AP使用连续分数排序。图例对应全部10类。')
    deck.image(slide, args.evaluation / 'precision_recall.png')
    for role, title in [('success','相对成功的验证样例'),('failure','典型失败的验证样例'),('complex','多实例复杂验证样例')]:
        ex = metrics['examples'][role]
        slide = deck.slide(f'{title}  image_id={ex["image_id"]}', f'真实验证样例，三任务输出来自同一次共享前向。细节见{args.evaluation}/examples.md。')
        deck.image(slide, args.evaluation/f'example_{role}_{ex["image_id"]}.png', h=5.)
        d=ex['detection']
        deck.text(slide,f'检测TP/FP/FN={d["TP"]}/{d["FP"]}/{d["FN"]}   该图前景mIoU={fmt(ex["segmentation"]["miou"])}',.65,6.5,12,.4,18)
    slide = deck.slide('真实平台的上传与分类结果', '截图来自实际Gradio页面原生视口；同一次真实操作的完整过程见演示视频.mp4。')
    deck.image(slide,args.platform_dir/'results_top.png', h=5.4)
    slide = deck.slide('真实平台的检测与分割结果', '截图来自同一次实际Gradio推理，包含原图检测框、分割叠加图及类别图例；完整操作见真实MP4。')
    deck.image(slide,args.platform_dir/'results_bottom.png', h=5.4)
    worst_det=min(metrics['detection'],key=lambda x:x['AP50'])
    worst_seg=min(metrics['segmentation'],key=lambda x:x['IoU'] if x['IoU'] is not None else 2)
    slide=deck.slide('局限与下一步', '不声称已知隐藏测试成绩。孔洞、互斥标签和多边形回填误差均在报告中披露。')
    deck.text(slide,f'检测弱类：{worst_det["name"]}  AP50={fmt(worst_det["AP50"])}\n分割弱类：{worst_seg["name"]}  IoU={fmt(worst_seg["IoU"])}',.65,1.65,12,1.25,24,True)
    poly=metrics['polygon_export']
    deck.text(slide,f'多边形与原预测mask的回填IoU={fmt(poly["mean_roundtrip_IoU"],6)}\n多边形对GT前景mIoU={fmt(poly["miou_against_GT"],6)}\n固定单划分与少数类使结论存在抽样不确定性\n继续优化尺寸分组召回和边界，维持三任务共同训练',.65,3.45,12,2.9,23)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    deck.deck.save(args.output)
    manifest={'output':str(args.output.resolve()),'slides':len(deck.deck.slides),'checkpoint_sha256':metrics['checkpoint_sha256'],
              'native_text_tables_charts':True,'metadata_confirmed':False,'status':'PARTIAL_METADATA_PENDING'}
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--comparison',type=Path,default=ROOT/'artifacts/experiment_comparison/runs.json')
    parser.add_argument('--platform-dir',type=Path,default=ROOT/'delivery/platform')
    parser.add_argument('--output',type=Path,default=ROOT/'delivery/汇报_资料待确认.pptx')
    build(parser.parse_args())
