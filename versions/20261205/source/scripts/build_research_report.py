"""Teacher-template report from closed research and the newly frozen model only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from statistics import mean, stdev
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from build_report import Report, CLASSES, ROOT, read_json, fmt

BASE = ROOT/'research/20261205'
KEYS = ['classification_map', 'detection_map50', 'segmentation_miou']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def summary_table(r, title, summary):
    rows = []
    for name, group in summary['groups'].items():
        for point in ['best', 'last']:
            n=len(group.get('seeds',summary.get('seeds',[42,43,44])))
            rows.append([f'{name} (n={n})', '均值选点' if point == 'best' else '固定末轮',
                         *[f'{m:.5f} ± {s:.5f}' for m, s in zip(group[point+'_mean'], group[point+'_sample_sd'])]])
    r.table(title, ['配方', '取点', '分类Macro-mAP', '检测mAP50', '前景mIoU'], rows, [0.55, .7, 1.65, 1.65, 1.65])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', type=Path, required=True)
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--export-pdf', action='store_true')
    args = p.parse_args()
    freeze = read_json(args.freeze); m = read_json(args.evaluation/'metrics.json'); cfg = m['config']
    assert cfg['model_type'] == 'yolo_joint' and m['validation_images'] == m['backbone_forward_calls'] == 117
    assert m['checkpoint_sha256'] == freeze['sha256'] == sha(freeze['checkpoint']) and m['test_data_used'] in [False, 0]
    identity = read_json(freeze['identity_evidence'])
    source_raw = read_json(BASE/'final_source_raw/metrics.json')
    assert source_raw['checkpoint_sha256'] == identity['training_source_sha256'] and source_raw['validation_images'] == 117
    assert source_raw['test_data_used'] in [False,0]
    exported = read_json(args.predictions/'export_manifest.json')
    assert exported['checkpoint_sha256'] == freeze['sha256']
    roundtrip = read_json(args.evaluation/'submission_roundtrip/audit.json')
    assert roundtrip['checkpoint_sha256'] == freeze['sha256'] and roundtrip['status'] == 'PASS_FULL_VALIDATION_JSON_ROUNDTRIP'
    assert exported['coverage']['processed'] == exported['backbone_forward_calls'] == 65
    assert all(row['status'] == 'PASS' for row in exported['official_checkers'].values())
    demo_cancel = read_json(BASE/'platform_demo_user_cancelled.json')
    assert demo_cancel['status'] == 'SKIPPED_BY_USER'
    adapter = read_json(BASE/'deployment_adapter_check.json')
    assert adapter['status'] == 'PASS_REAL_NEW_AND_LEGACY_ADAPTER'
    cases = read_json(args.evaluation/'paper_examples/manifest.json')
    assert cases['checkpoint_sha256'] == freeze['sha256'] and len(cases['cases']) == 3
    errors = read_json(args.evaluation/'error_analysis.json')
    assert errors['checkpoint_sha256'] == freeze['sha256'] and errors['validation_images'] == 117
    bootstrap = read_json(BASE/'final_vs_old_bootstrap.json')
    assert bootstrap['candidate_sha256'] == sha(args.evaluation/'validation_predictions_and_truth.json')
    assert all(abs(value-m[k])<1e-8 for k,value in zip(KEYS,bootstrap['candidate_point']))
    loss = read_json(BASE/'loss_results/summary.json')
    yolo = read_json(BASE/'yolo_results/summary.json')
    performance = read_json(BASE/'performance_results/summary.json')
    for name in ['serial_queue', 'confirmed_evaluations_v2', 'confirmed_last_evaluations_v2', 'fusion_evaluations']:
        allowed={'serial_queue':['CLOSED_USER_SCOPE'],'confirmed_evaluations_v2':['COMPLETE_AVAILABLE_RUNS_USER_CLOSED'],
                 'confirmed_last_evaluations_v2':['COMPLETE_AVAILABLE_RUNS_USER_CLOSED']}.get(name,['COMPLETE'])
        assert read_json(BASE/name/'execution.json')['status'] in allowed
    gates = {name: read_json(BASE/name/'execution.json') for name in ['photometric_gate_v2', 'segmentation_balance_gate']}
    assert all(g['status']=='CANCELLED_BY_USER_BEFORE_TRAINING' and g['training_runs_started']==0 for g in gates.values())
    audit = read_json(BASE/'data_audit.json')
    old = read_json(ROOT/'artifacts/final_model.json')['validation_metrics']
    template = ROOT/'artifacts/teacher_sources/report_template.docx'
    args.output.mkdir(parents=True, exist_ok=False)
    r = Report(template)
    r.doc.styles['ReportHeading1'].font.size = Pt(20)
    directory = next(para for para in r.doc.paragraphs if para.text == '目录')
    english = directory.insert_paragraph_before('Table of Contents', style='ReportCaption')
    directory._p.addnext(english._p)
    english.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in english.runs:
        run.font.name = 'Verdana'; run.font.size = Pt(14); run.font.bold = True
    for run in directory.runs:
        run.font.name = 'Verdana'; run.font.size = Pt(20)
    r.heading('一 项目概述')
    r.p('本项目使用课程遥感图像，在同一可训练共享特征网络上联合完成图像多标签分类、目标检测和语义分割。研究目标是建立可信评价、提高三个任务的实际表现，并交付能由同一联合权重驱动的平台及教师规定的预测文件。模型效果优先，界面只保留稳定完成任务所需功能。')
    r.p(f'本文最终值来自同一冻结权重在固定117张开发验证图像上的独立重算：分类Macro-mAP {fmt(m[KEYS[0]],6)}、检测mAP@0.5 {fmt(m[KEYS[1]],6)}、前景mIoU {fmt(m[KEYS[2]],6)}。三项均为一个checkpoint的结果，没有分别取三个任务的峰值。官方65张测试图没有可见真值，本文不报告隐藏测试精度。')
    r.p('贡献包括三个头的共享组装与联合优化、数据/度量复核、损失因素对照、多种子配对重复、有限推理协同、失败方案记录与统一平台。YOLO11s结构及检测器损失复用Ultralytics；独立MIL分类塔、语义解码器、数据接口与联合评估为本工程集成实现。本文不声称重新发明YOLO、TOOD或GFL，也不把旧独立模型拼接为统一模型。[4,5,7]')
    r.p('实验边界：没有新增外部图像、伪标签或外部数据集，没有下载新预训练权重。YOLO初始化继承已有课程检测器及其历史COCO预训练；旧ResNet18系统继承历史ImageNet初始化。预训练来源与新增训练数据是不同事实，二者均明确披露。')

    r.heading('二 数据集设计')
    r.p('教师数据包含585张有标注图像、3528个目标框和3528条分割区域，固定划分468训练、117验证，验证含664个目标。沿用原实验五保存的图像ID划分，三个任务的ID、尺寸与1—10类别映射一致。65张官方测试图只在模型及推理配置冻结后导出。')
    r.p('数据审计检查文件、解码尺寸、坐标范围、区域、跨任务一致性、划分不重叠与SHA。字节重复及预定阈值的DCT近重复筛查未发现跨划分重复；这不能证明地理来源独立。588个训练相关原始输入的中期SHA复查全部相同，冻结前另行复查。教师文件、原始数据和历史模型保持只读。')
    dist = audit['class_distribution']
    r.table('固定划分的类别支持', ['类别', '训练图/框', '验证图/框', '验证前景像素'],
            [[name, f'{dist["train"][name]["images"]}/{dist["train"][name]["instances"]}',
              f'{dist["val"][name]["images"]}/{dist["val"][name]["instances"]}', dist['val'][name]['independent_gt_pixels']] for name in CLASSES],
            [2.1, 1.2, 1.2, 1.7])
    r.p('保持纵横比letterbox，图像、框和mask共享缩放和平移；mask最近邻缩放，填充255不参与损失。H/V和90度旋转只用于训练，三任务同步变换。网络入口把统一接口的ImageNet归一化还原为RGB 0—1，再进入YOLO。')
    r.p('训练mask采用背景加十类互斥标签，原训练区域有100个跨类重叠像素，按原标注绘制顺序处理。验证按每类独立区域并集构造原尺寸真值，跨类重叠为0。不能用训练单标签覆盖后的mask代替独立逐类验证真值。')

    r.heading('三 模型设计与训练')
    r.heading('3.1 一个共享特征网络与三个头', 2)
    r.p('YOLO11s骨干与颈部作为同一可训练共享网络，只执行一次前向。P3/P4/P5连接检测头和独立MIL图像分类塔；C2与P3连接分割解码器。分类塔初值复制检测分类塔，但使用独立参数存储和图像BCE更新，正式训练后不等同于检测塔。')
    r.p('MIL塔产生十类空间logit，并在三个尺度和空间位置取每类最大值。语义头融合128通道C2和128通道P3，经96通道卷积、原画布上采样和64通道细化输出11类logit。总参数9,892,503，可训练参数9,892,487；DFL的16个积分投影系数保持框架数学常量。')
    r.figure(BASE/'figures_v2/shared_yolo_training.png', '实际共享架构及三任务联合梯度路径')
    r.p('真实训练样本测试验证了三项loss分别给同一共享首层产生有限非零梯度、分类/检测塔存储独立及一个联合optimizer步骤改变共享首层；每个正式GPU run首轮还记录首层变化。两图测试只证明实现连通，性能由完整117图评价。')
    r.heading('3.2 联合目标与优化设置', 2)
    r.p('L = lambda_c L_image + lambda_d L_det + lambda_s (L_CE + L_Dice)。L_image为多标签BCE；检测为TaskAligned目标分配、CIoU/BCE/DFL，内部gains为7.5/0.5/1.5，top10、alpha0.5、beta6，移除框架额外batch乘数；分割原CE背景权重0.25，Dice对batch中有真值的前景类平均。三个任务系数始终正，从首batch共同更新共享参数。[4,5]')
    r.table('共享YOLO正式训练设置', ['设置', '实际值'], [
        ['画布 / batch / 预算', '640 / 4 / 每次完整60轮'],
        ['优化器 / weight decay', 'AdamW / 0.0001'],
        ['学习率：共享 / 检测 / 分类 / 分割', '0.00001 / 0.0001 / 0.0001 / 0.001'],
        ['调度 / 数值稳定', 'cosine到初值3%；AMP；检测loss FP32；联合梯度裁剪5'],
        ['几何增强 / 种子', '同步H/V/rot90；42、43、44'],
        ['最终实际配方 / 所选轮', f'{cfg["weights"]} / {m["checkpoint_epoch"]}（完整训练预算结束后选择）']], [2.5,3.7])
    r.p('全部YOLO重复共享同一既有课程检测初始化，种子改变新语义头初值、shuffle及增强；描述的是条件微调变异，不是三次独立检测预训练。源检测run完整80轮，但best.pt的epoch被剥离为-1；与源CSV第79轮匹配只作已记录推断，不能称为第80轮权重或单条140轮训练链。')
    r.p('硬件为RTX4060 Laptop 8GB，实际Torch2.11.0+cu128、torchvision0.26.0、Ultralytics8.4.192；Python3.13.3、NumPy2.5.2。保存逐轮loss、三指标、逐类、best/last、优化器/调度/GradScaler与RNG。初轮出现AMP跳步的run保留原NaN梯度诊断及实际跳步数，不把跳过的batch说成成功更新。GPU竞争和一次挂起/恢复已记录，相关墙钟不作公平吞吐比较。')
    r.heading('3.3 固定推理读出与实验选择', 2)
    r.p('一次共享forward内，分类z=0.25 z_MIL+0.75 max_anchor(z_det)，独立图像头仍有25%贡献；beta1仅诊断、不作为最终设置。分割前景加log(sigmoid(z_MIL))，背景logit加1，始终使用融合前的MIL先验；检测不加图像先验。画布640、温度T1、NMS0.6、检测floor0.001、最多300框。全局设置在seed43/44开始前固定，raw网络与推理协同结果分开报告。')
    r.figure(BASE/'figures_v2/shared_yolo_inference.png', '一次前向内的固定推理读出，不增加模型或编码器')
    r.p('原训练best用三指标内部均值选一个checkpoint，并报告固定末轮。最终候选复核已保存的检测/分割Pareto点、各run原best及既有第37轮候选；每项用同一固定读出完整重算。这个均值不是教师评分公式，最终单模型选择另列各任务取舍。相同验证集已经用于历史及当前开发，不是新盲测。[6]')

    r.heading('四 平台设计与实现')
    r.p('平台采用Gradio，上传PNG/JPEG后可选择auto/cpu/cuda，一次调用同一冻结共享模型，输出十类分类分数、原图检测框与置信度、原图分割叠加及十类图例，下载JSON、mask和可视化ZIP。设备/权重/输入异常及重复点击有实际错误处理与队列。')
    r.p('预处理→一次共享前向→分类读出/框解码/原图mask恢复→展示与下载。界面显示阈值只影响显示框；正式导出使用冻结的0.001，与计算AP的候选下限一致。分类展示是多标签，不做十类softmax。')
    r.p('统一推理接口已经接入最终共享YOLO模型，并保留旧FCOS分派。真实验证图像1/526的新版分类分数、检测框和原图mask与完整CPU保存输出一致，每次共享网络只调用一次；旧分派在相同单图CPU条件下与训练快照中的改动前源码一致。该检查属于推理接口集成，不能代替完整模型评价或浏览器交互验收。')
    r.p('用户已明确取消平台演示、新截图、录屏和视频，状态SKIPPED_BY_USER；本轮不提供这些新证据，也不拿旧模型UI图冒充新结果。平台源码、启动方式和真实图像后端验证保留。功能说明来自实际代码和接口检查，不能把服务启动日志说成演示已经完成。')
    r.p('启动：python app.py --checkpoint artifacts/final_model_20261205_v2/best_joint.pt。源码ZIP解压后则显式传入相邻../weights/best_joint.pt。运行环境和原图尺寸输出规则见README。')

    r.heading('五 实验结果与分析')
    r.heading('5.1 评价定义与独立重算', 2)
    r.p('分类为逐类并列分数组阶梯积分AP、十类等权Macro-mAP；已用sklearn数值参考核对。检测按同图同类最高IoU一对一贪心匹配、IoU≥0.5，101点插值AP，原图坐标、类内NMS0.6；P/R/F1辅助阈值0.25。分割恢复原图，整117图累计逐类TP/FP/FN后求前景IoU均值，不含背景。教师没有公开隐藏评价实现，本文不把本地口径称为隐藏评分。')
    r.p('独立重算是从已完成权重另行执行完整117图，核对与训练GPU日志的三项差值；底层部分度量函数共用，同时另有数值参考与解析匹配测试，不能声称两个完全独立盲评系统。原mean-best和固定末轮均独立复算，不能用2张smoke结果替代正式评价。')
    r.heading('5.2 损失权重与训练策略受控对照', 2)
    summary_table(r, 'FCOS损失2×2因素对照，三种子mean±sample SD', loss)
    r.p('此对照从相同384联合初始化开始，512、24轮；111/112/311/312分别改变分类1或3、分割1或2，检测保持1。固定last的312−111为分类+.001061、检测−.001342、分割+.001464；best点为−.000710/+.003180/−.000444。3:1:2没有全面支配1:1:1，也不能直接推广为新架构的最优权重。未归一化的系数和还包含总梯度尺度、裁剪及优化器作用。')
    summary_table(r, 'FCOS旋转对照实际完成项：对照n=3、旋转n=2，完整24轮', performance)
    explored = read_json(BASE/'performance_exploration/execution.json')['results']
    r.table('FCOS旋转与EMA的seed42探索，原mean-best', ['旋转 / EMA', '分类', '检测', '分割'],
            [[f'{row["rotation90"]} / {row["ema_decay"]}', *[fmt(row['best_metrics'][k],6) for k in KEYS]] for row in explored],
            [1.7,1.5,1.5,1.5])
    r.p('EMA与rot90+EMA的seed42探索原结果全部保留。用户在当前none_seed44训练中停止其余未开始项；该run仍完整24轮，rot90_seed44取消。配对差值只用共同seed42/43（n=2），不能把多出的none_seed44当作一个配对，也不能写成旋转三种子已完成。FCOS与YOLO初始化及预算不同，跨架构差值不解释为唯一结构因素。')
    summary_table(r, '共享YOLO权重配对，640/60轮三种子raw指标', yolo)
    r.figure(BASE/'report_figures/paired_final_epoch.png', '共享YOLO固定末轮的三种子配对结果（GPU raw指标）')
    r.p('所有mean-best一行都来自一个实际checkpoint，固定last为完整60轮。SD使用ddof=1；n=3仅描述给定初始化条件下的波动，不作强显著性或普遍最优主张。推理融合增益不回填到raw训练曲线。')
    for point,label in [('best','原mean-best'),('last','固定末轮')]:
        paired = yolo['paired_candidate_minus_control'][point]['each_seed']
        positive = [sum(row[index]>1e-12 for row in paired) for index in range(3)]
        r.p(f'{label}下312减111，分类/检测/分割取得正差的种子数分别{positive[0]}/3、{positive[1]}/3、{positive[2]}/3。平均正差并不保证每次重复都改善，检测的个别种子贡献尤其需要与SD一起解读。')
    deployed_rows = []
    fused_best = read_json(BASE/'fusion_evaluations/execution.json')['results']
    fused_last = read_json(BASE/'confirmed_last_evaluations_v2/execution.json')['results']
    for recipe in ['111', '312']:
        for point, source_rows, field in [('best', fused_best, 'fixed_fusion_metrics'), ('last', fused_last, 'fixed_inference_metrics')]:
            selected = [next(row[field] for row in source_rows if row['run_name'] == f'research_20261205_yolojoint_loss{recipe}_s{seed}') for seed in [42,43,44]]
            deployed_rows.append([recipe, point, *[f'{mean(row[k] for row in selected):.5f} ± {stdev(row[k] for row in selected):.5f}' for k in KEYS]])
    r.table('独立CPU完整117图，跨种子固定同一部署读出', ['配方', '取点', '分类Macro-mAP', '检测mAP50', '前景mIoU'], deployed_rows,
            [.55,.7,1.65,1.65,1.65])
    r.heading('5.3 弱类优化与负结果', 2)
    for name, gate in gates.items():
        r.p(f'{name}：{gate["status"]}。用户明确结束性能优化，方案尚未开始GPU训练即取消，n=0、性能未知，没有门槛评估或复验结果；保留先前协议、代码及工程测试，不把取消当作负结果。')
    r.p('HSV与训练像素频率CE加权只完成实现/工程验证，二者均未训练、未用于最终模型。没有为了补齐计划继续训练或追加优化。已实际运行的其他诊断及负结果如下。')
    r.p('其余无增益：检测图像先验alpha0.25/0.5/1在已测旧/新模型均降AP；直接推理512/768/896/1024没有超过640的检测/分割；训练集BN重估使三项分别下降约.002264/.010635/.005892；分割先验改用融合分类概率只+.000220，低于预定+.001门槛。均未采用，原权重、完整候选表和失败原因保留。有限负结果不能推出所有条件都无效。')
    r.heading('5.4 最终单模型与每类表现', 2)
    initialized = read_json(BASE/'evaluation_yolo_v2_initialization_only/metrics.json')
    r.table('初始化、联合训练与固定推理读出分开比较', ['状态', '分类Macro-mAP', '检测mAP50', '前景mIoU'],
            [[label, *[fmt(row[k],6) for k in KEYS]] for label,row in [('YOLO课程初始化，联合训练0轮',initialized),('所选联合训练源，raw读出',source_raw),('同权重，固定完整读出',m)]],
            [2.0,1.4,1.4,1.4])
    r.p('零轮检查已继承强课程检测初始化，分类/检测已有较高值，而新语义头随机。不能把初始化能力全部归功于联合训练；raw图像分类不保证相对零轮单调上升。固定分类融合和分割先验的收益属于推理读出，不能改写为训练收益。该零轮记录是实际完整117图检查，非随机语义头的有效分割基线。')
    r.table('新旧完整共享模型的独立117图验证', ['模型', '分类Macro-mAP', '检测mAP50', '前景mIoU'],
            [['旧FCOS冻结模型', *[fmt(old[k],6) for k in KEYS]],
             ['本次最终冻结模型', *[fmt(m[k],6) for k in KEYS]],
             ['差值', *[f'{m[k]-old[k]:+.6f}' for k in KEYS]]], [1.7,1.5,1.5,1.5])
    r.p(f'最终来源{freeze["source_run"]}第{freeze["source_epoch"]}轮；完整预算{freeze["training_epochs_completed"]}轮，冻结SHA {freeze["sha256"]}。推理设置变更不改变任何训练state tensor，冻结后再次完整复算，随后才导出65图。实际选型依据附MODEL_SELECTION.md，保留被拒候选及任务取舍。')
    r.table('最终逐类三任务结果', ['类别', '验证正图/框', '分类AP', '检测AP50', '分割IoU'],
            [[c['name'], f'{c["TP"]+c["FN"]}/{d["GT"]}', fmt(c['AP'],5), fmt(d['AP50'],5), fmt(s['IoU'],5)]
             for c,d,s in zip(m['classification'],m['detection'],m['segmentation'])], [2.0,1.1,1.0,1.0,1.1])
    r.figure(BASE/'report_figures/metrics_by_class.png', '十类指标，完整呈现弱类')
    r.figure(BASE/'report_figures/precision_recall.png', '最终原图分类与检测PR曲线')
    r.figure(BASE/'report_figures/training_curves.png', '所选完整训练run的任务损失与原始验证指标曲线')
    tp, fp, fn = [sum(c[k] for c in m['classification']) for k in ['TP','FP','FN']]
    dtp, dfp, dfn = [sum(c[k] for c in m['detection']) for k in ['TP','FP','FN']]
    r.p(f'分类0.5阈值TP/FP/FN={tp}/{fp}/{fn}；AP是排序指标，即使Macro-mAP=1也不能说标签全部正确。检测0.25阈值TP/FP/FN={dtp}/{dfp}/{dfn}。逐类支持和计数与AP一并报告，不靠改变展示阈值掩盖漏检。')
    r.table('原图目标面积分层的检测召回，固定阈值0.25', ['原图面积', 'GT', 'TP', 'FN', '召回'],
            [[label,*[row[k] for k in ['GT','TP','FN']],fmt(row['recall'],5)] for label,row in
             [(label,errors['detection']['native_area_bins'][key]) for key,label in
              [('small_native_lt_32_squared','小于32²'),('medium_native_32_to_96_squared','32²到96²'),('large_native_ge_96_squared','至少96²')]]],
            [2.0,1.0,1.0,1.0,1.2])
    decomposition=errors['detection']['FN_candidate_decomposition']
    r.table('漏检对应的已保存候选诊断', ['候选条件', 'FN数量'],
            [[errors['detection']['FN_candidate_labels_zh'][key],value] for key,value in decomposition.items()], [5.1,1.1])
    r.p('尺寸箱按原图GT面积定义，是固定阈值的召回统计，不称为官方COCO APsmall。候选重叠诊断不等于可以直接回收的TP，仍受一对一匹配、得分及NMS影响；不把“存在邻近候选”写成方法已经解决漏检。')
    weakest=sorted(m['segmentation'],key=lambda row:row['IoU'])[:3]
    r.table('最终三个最低IoU类别的像素错误', ['类别','IoU','像素精确率','像素召回','FP / FN'],
            [[row['name'],fmt(row['IoU'],5),fmt(row['precision'],5),fmt(row['recall'],5),f'{row["FP"]} / {row["FN"]}'] for row in weakest],
            [1.6,1.0,1.1,1.1,1.4])
    r.p(f'分割多边形JSON回填后对真值mIoU={fmt(m["polygon_export"]["miou_against_GT"],6)}，相对原生mask变化{m["polygon_export"]["miou_change_from_native_mask"]:+.8f}；外轮廓填孔、孤立点/线舍弃是表达限制。预测自身回填一致率不能当对真值精度。')
    r.heading('5.5 真实易例、失败例与密集例', 2)
    for role, label in [('success','易例'),('failure','失败例'),('complex','多实例复杂例')]:
        example = m['examples'][role]; iid = example['image_id']
        r.figure(args.evaluation/'paper_examples'/f'{role}_{iid}_classification.png', f'{label} image_id={iid}：原图与十类分类分数，蓝色条为真值阳性；分数显示三位小数')
        r.figure(args.evaluation/'paper_examples'/f'{role}_{iid}_spatial.png', f'{label} image_id={iid}：同图检测和分割真值/预测；检测展示阈值0.25')
        c, d = example['classification'], example['detection']
        r.p(f'该图分类TP/FP/FN={c["TP"]}/{c["FP"]}/{c["FN"]}，检测TP/FP/FN={d["TP"]}/{d["FP"]}/{d["FN"]}，单图前景mIoU={fmt(example["segmentation"]["miou"],6)}。单图IoU只作误例分析，总体成绩由全验证像素累计。误例选择规则不参与训练选模；尺寸、低分、低重叠和漏候选需按逐目标记录区分，不能单凭一张图断言原因。')
    r.heading('5.6 不确定性、65图导出与复现', 2)
    r.table('同117图通过真实提交序列化后的指标', ['表示', '分类Macro-mAP', '检测mAP50', '前景mIoU'],
            [[label, *[fmt(roundtrip[field][k],6) for k in KEYS]] for label,field in [('原生输出','native'),('JSON读回','serialized')]],
            [1.7,1.5,1.5,1.5])
    r.p('此处将真实验证预测通过正式导出相同的三位小数格式器、float32 XYXY到XYWH和多边形JSON再读回，独立重算117图，不重新选择任何设置。量化分数会产生并列，检测并列采用原确定输入顺序；隐藏评价对并列的处理未知。该117图文件不是官方65图提交，不运行要求65图覆盖的checker来伪称通过。')
    intervals=bootstrap['candidate_minus_baseline_percentiles_2.5_50_97.5']
    supported=bootstrap['paired_difference_complete_support_sensitivity_percentiles']
    r.table('最终模型减旧完整FCOS，配对图像bootstrap 95%条件区间', ['指标','点差','全部抽样区间','完整类别支持区间'],
            [[label,f'{m[k]-old[k]:+.6f}',f'[{intervals[0][i]:+.5f}, {intervals[2][i]:+.5f}]',
              f'[{supported[0][i]:+.5f}, {supported[2][i]:+.5f}]'] for i,(k,label) in enumerate(zip(KEYS,['分类Macro-mAP','检测mAP50','前景mIoU']))],
            [1.4,1.0,1.9,1.9])
    r.p(f'配对图像bootstrap以整张图像为抽样单位，保留其全部框和像素；重复图像作为不同副本处理。实际{bootstrap["samples"]}次中{bootstrap["bootstrap_draws_missing_classification_GT_class"]}次缺分类支持，另报{bootstrap["complete_class_support_draws"]}次完整支持敏感性。它只反映给定最终checkpoint、已用开发集上的图像抽样波动，不含训练方差、不消除选模偏差或未知地理聚类。训练重复性以三种子SD另外描述，不把条件区间当盲测或强显著性证明。[6]')
    r.table('三份65图预测的原样官方格式检查', ['任务', '状态', 'exit code'],
            [[task, row['status'], row['exit_code']] for task,row in exported['official_checkers'].items()], [2.5,2.5,1.2])
    r.p(f'共处理65图、65次共享前向，三份JSON使用同一冻结权重。正式命名状态：{exported["submission_naming_status"]}；身份待确认时中性内部文件及占位alias仅供格式测试，不能冒充正式姓名。checker PASS只代表格式，隐藏精度未知。')
    r.p('复现提供固定split、数据/教师原件SHA、初始化来源、全部配置/命令/依赖、逐轮日志、原mean-best/固定last、训练源码快照、独立评价与逐图真值/预测、最终权重SHA、源包解压测试。源码ZIP不含数据集/环境/大权重；总交付及公开研究资产另附权重与数据获取说明，原始输入和历史成果保持不变。')

    r.heading('六 总结与成员分工')
    r.p('本次研究以度量正确性、受控对照和共享模型性能为主线，完成由旧完整联合模型到新共享YOLO三任务系统的真实训练与验证。模型来源、条件重复的局限、无增益改动、分类阈值错误与分割弱类均保留。不能从开发集点值、格式PASS或少量重复推断隐藏测试成绩或性能全局极限。')
    r.p('限制包括数据规模与少数类支持有限、单固定开发划分反复使用、初始化和预算影响跨架构比较、地理相关性未知、互斥mask及多边形表达限制。没有使用额外数据弥补这些限制；后续新数据或新的盲测实验需另立协议，不能逆向使用65图调参。')
    r.table('成员资料与实际分工', ['项目', '当前真实状态'], [
        ['组号 / 指定提交成员姓名学号', '用户答复待定，封面保留原空栏'],
        ['学院 / 专业 / 班级 / 指导老师', '待定，不从旧作业推断'],
        ['全部成员及实际分工', '待成员据实确认，不编造人工作贡献'],
        ['最终提交命名 / 截止时间', '待定；技术产物不等于身份资料已齐全']], [2.5,3.7])
    r.p('参考文献', 'ReportHeading2')
    for i, ref in enumerate(read_json(BASE/'references_v2/metadata_audit.json'), 1):
        f = ref['selected_fields']
        author=f['author'].replace(' and ', ', ').replace(r"{\'e}", 'é')
        r.p(f'[{i}] {author}. {f["title"]}. {f["booktitle"]}, {f["year"]}: {f.get("pages", "未列页码")}. '+(f'DOI: {f["doi"]}.' if f.get('doi') else f'官方来源: {f["url"]}'))
    r.p('[7] Ultralytics. YOLO11文档与8.4.192实现. https://docs.ultralytics.com/models/yolo11/；https://github.com/ultralytics/ultralytics （访问2026-12-05，以本机保存源码版本为准）。')
    r.p('证据索引', 'ReportHeading2')
    r.p('research/20261205/METHODS.md、各PROTOCOL/AMENDMENT、各execution.json、loss_results/yolo_results/performance_results、confirmed_evaluations_v2与confirmed_last_evaluations_v2、fusion_evaluations、NEGATIVE_RESULTS.md；outputs/<run>/；最终MODEL_SELECTION及freeze manifest；delivery/FINAL_AUDIT.md。所有表格指标可回溯到实际JSON/CSV，不把计划状态写成结果。')
    assert not r.missing, r.missing
    document = args.output/'共享多任务课程设计报告_身份待定.docx'
    r.save(document)
    manifest = {'status': 'BUILT_PENDING_RENDER_AND_METADATA', 'docx': str(document.resolve()),
                'checkpoint_sha256': freeze['sha256'], 'template_sha256': sha(template),
                'validation_metrics': {k:m[k] for k in KEYS}, 'figures': r.figure_number, 'tables': r.table_number,
                'cover_xml_preserved_except_title': True, 'metadata_confirmed': False,
                'visual_qa': 'NOT_RUN'}
    (args.output/'report_build_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.export_pdf:
        quote = lambda value: "'"+str(value).replace("'", "''")+"'"
        command = ("$word=New-Object -ComObject Word.Application; $word.Visible=$false; $word.DisplayAlerts=0; "
                   "try {$doc=$word.Documents.Open("+quote(document.resolve())+");"
                   "$doc.Fields.Update() | Out-Null; foreach($toc in $doc.TablesOfContents){$toc.Update()};"
                   "$doc.Save(); $doc.ExportAsFixedFormat("+quote(document.with_suffix('.pdf').resolve())+",17);"
                   "$doc.Close(0)} finally {$word.Quit()}")
        subprocess.run(['powershell','-NoProfile','-Command',command], check=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
