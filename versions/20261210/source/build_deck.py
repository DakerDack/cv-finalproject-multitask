"""Fill the supplied native template with frozen, source-mapped research evidence."""
from pathlib import Path
import json,hashlib,shutil,copy,xml.etree.ElementTree as E
from PIL import Image

B=Path(__file__).resolve().parent;ROOT=B.parents[1];W=B/'template_work';A=W/'authoring-svg-flat';N=W/'notes';I=W/'images'
R=ROOT/'research/20261205';S=ROOT/'delivery/supplement_20261209'
NS='http://www.w3.org/2000/svg';E.register_namespace('',NS)
def q(s):return '{'+NS+'}'+s
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def el(parent,tag,**attrs):return E.SubElement(parent,q(tag),{k.replace('_','-'):str(v)for k,v in attrs.items()})
WINE='#8C0A41';BLUE='#527EAF';TEAL='#42949E';GOLD='#C79C60';DARK='#243443';GRAY='#5B6772'
pages=[];assetmap={}
def asset(p):
    p=Path(p);name=hashlib.sha256(p.read_bytes()).hexdigest()[:10]+'_'+p.name
    if name not in assetmap:shutil.copyfile(p,I/name);assetmap[name]=str(p.relative_to(ROOT))
    return '../images/'+name
def group(r,ident,x,y,w,h):return el(r,'g',id=ident,**{'data-pptx-bounds':f'{x} {y} {w} {h}'})
def text(r,x,y,t,size=22,color=DARK,bold=False,anchor='start'):
    n=el(r,'text',x=x,y=y,font_size=size,fill=color,font_weight='bold'if bold else'normal',text_anchor=anchor);n.text=t;return n
def lines(r,x,y,items,size=22,color=DARK,step=None,bold=False):
    n=text(r,x,y,items[0],size,color,bold)
    for t in items[1:]:el(n,'tspan',x=x,dy=step or size*1.6).text=t
    return n
def line(r,x,y,xx,yy,color='#D2D9DF',sw=1.5):return el(r,'line',x1=x,y1=y,x2=xx,y2=yy,stroke=color,stroke_width=sw)
def rect(r,x,y,w,h,fill='#F1F5F8',stroke='none',rx=0):return el(r,'rect',x=x,y=y,width=w,height=h,rx=rx,fill=fill,stroke=stroke,stroke_width=1.5)
def arrow(r,x,y,xx,yy,color=WINE):
    line(r,x,y,xx,yy,color,2)
    if abs(xx-x)>abs(yy-y):
        sign=1 if xx>x else -1;pts=f'{xx},{yy} {xx-sign*10},{yy-5} {xx-sign*10},{yy+5}'
    else:
        sign=1 if yy>y else -1;pts=f'{xx},{yy} {xx-5},{yy-sign*10} {xx+5},{yy-sign*10}'
    el(r,'polygon',points=pts,fill=color)
def image(r,path,x,y,w,h):
    iw,ih=Image.open(path).size;s=min(w/iw,h/ih);rw,rh=iw*s,ih*s
    return el(r,'image',href=asset(path),x=x+(w-rw)/2,y=y+(h-rh)/2,width=rw,height=rh,preserveAspectRatio='xMidYMid meet')
def node(r,x,y,w,h,title,sub='',color=BLUE):
    r=el(r,'g')
    rect(r,x,y,w,h,'#F2F6F9',color,8);text(r,x+w/2,y+31,title,23,color,True,'middle')
    if sub:text(r,x+w/2,y+61,sub,17,GRAY,False,'middle')
def table(r,x,y,width,headers,rows,col=None,fontsize=20,rowheight=48,highlight=None):
    r=el(r,'g')
    col=col or [1/len(headers)]*len(headers);xx=[x]
    for c in col:xx.append(xx[-1]+width*c)
    rect(r,x,y,width,rowheight,WINE)
    for j,v in enumerate(headers):text(r,xx[j]+12,y+rowheight*.67,v,fontsize,'#FFFFFF',True)
    for k,row in enumerate(rows):
        yy=y+(k+1)*rowheight
        if k==highlight:rect(r,x,yy,width,rowheight,'#F8EAF0')
        elif k%2==0:rect(r,x,yy,width,rowheight,'#F3F6F8')
        for j,v in enumerate(row):text(r,xx[j]+12,yy+rowheight*.67,str(v),fontsize,WINE if k==highlight else DARK,k==highlight)
        line(r,x,yy+rowheight,x+width,yy+rowheight,'#E0E4E8',.7)
def new(title,section,claim,sources,notes,cover=False):
    src=1 if cover else 2;r=copy.deepcopy(bases[src]);idx=len(pages)+1
    r.set('font-family','Microsoft YaHei, Arial, sans-serif')
    for n in r.iter(q('g')):
        if n.get('data-pptx-ph-type')=='sldNum' or n.get('id') in ('shape-16','shape-17412'):
            for tx in n.iter(q('text')):tx.text=str(idx);tx.set('fill',WINE if cover else '#FFFFFF')
    if not cover:
        g=group(r,'paper-header',48,94,1184,88);text(g,48,129,title,31,WINE,True);text(g,49,166,claim,21,GRAY)
        f=group(r,'paper-footer',48,636,1090,63);text(f,48,659,section.upper(),15,'#FFFFFF',True);text(f,48,687,'共享多任务遥感视觉  /  课程设计研究汇报  /  2026.12',16,'#FFFFFF')
    pages.append({'number':idx,'title':title,'section':section,'claim':claim,'source_slide':src,'sources':sources,'notes':notes,'root':r})
    return r,group(r,'paper-exhibit',48,184,1184,382)
def caption(r,s):
    g=group(r,'paper-caption',48,574,1184,35);text(g,49,597,s,16,GRAY)
def plot(title,section,claim,stem,caption_text,notes,source):
    r,g=new(title,section,claim,[source],notes);image(g,B/'figures'/f'{stem}.png',52,188,1176,374);caption(r,caption_text)
def bullets(g,items,x=60,y=225,step=76,size=24):
    for k,(head,body) in enumerate(items):
        text(g,x,y+k*step,head,size,WINE,True)
        if body:text(g,x,y+31+k*step,body,size-4,GRAY)

def main():
    global bases
    bases={j:E.parse(A/f'slide_{j:02}.svg').getroot()for j in(1,2)};N.mkdir(exist_ok=True)
    m=read(R/'final_evaluation/metrics.json');a=read(R/'loss_results/summary.json');y=read(R/'yolo_results/summary.json')
    r,g=new('共享多任务遥感视觉', '封面','', ['artifacts/final_model_20261205_v2.json','research/20261205/final_validation_audit.json'],
        '本汇报介绍一个共享可训练骨干的遥感多任务系统，并以完整验证、受控对照和失败分析说明实际效果。汇报采用会议论文的论证结构，所有性能数字均来自已保存的真实课程实验。',True)
    # The supplied cover's logo occupies the upper-left; all additions avoid it.
    r.remove(g);g=group(r,'cover-title',285,90,930,210)
    text(g,290,133,'COMPUTER VISION  ·  RESEARCH PRESENTATION',17,WINE,True)
    lines(g,285,204,['共享多任务遥感视觉','从联合训练到可信验证'],43,WINE,54,True)
    g=group(r,'cover-abstract',80,332,1120,264)
    text(g,80,362,'一个可训练骨干  /  分类、检测、语义分割  /  同一冻结权重',24,DARK,True)
    for x,v,l,c in [(82,'1.000000','分类 Macro-mAP',BLUE),(475,'0.968044','检测 mAP@0.5',TEAL),(863,'0.789336','前景 mIoU',WINE)]:
        text(g,x,444,v,46,c,True);text(g,x+2,483,l,21,GRAY)
    text(g,82,539,'固定 117 图验证集  ·  25 个完整新 run  ·  65 图规范预测与官方格式检查',21,DARK)
    text(g,82,578,'组号、成员及指导教师：待确认',18,GRAY)

    r,g=new('研究问题：同一幅图像，需要三个粒度的答案','01 / 问题与数据','同时回答“有什么、在哪里、像素属于什么类别”。',['CODEX_MASTER_TASK.md','src/yolo_joint.py'],
        '课程任务包含图像级多标签分类、实例框检测和像素级语义分割。我们用同一张输入图像的共享特征生成三种输出，再分别评价三个任务，避免只用一个综合分数掩盖短板。')
    for x,t,s,c in[(55,'图像级分类','10 类独立概率',BLUE),(461,'实例级检测','类别、置信度、边界框',TEAL),(867,'像素级分割','背景 + 10 个前景类',GOLD)]:node(g,x,215,354,92,t,s,c)
    image(g,R/'final_evaluation/paper_examples/success_214_classification.png',54,327,500,215)
    lines(g,606,368,['核心约束','共享同一个可训练编码器','三个任务损失共同更新参数','以完整三项验证成绩选择一组权重'],25,DARK,48,False)
    caption(r,'图像来自真实验证 ID 214 的已保存分类结果；三个任务均独立计分。')

    r,g=new('工作贡献：实现、实验与可复核证据','01 / 问题与数据','贡献范围是课程系统设计与实证分析，不宣称新算法或领域最优。',['research/20261205/user_scope_stop_execution.json','delivery/FINAL_AUDIT.md'],
        '我们的工作包括真实共享模型实现、固定划分下的联合训练、完整对照复核以及可交付推理系统。共完成二十五个新训练运行和八百一十六个新训练轮次，并保留全部最佳与末轮的独立验证证据。这里的贡献是工程与实证工作，不是对算法首创性的声称。')
    for x,n,l,c in[(60,'25','完整新训练 run',BLUE),(458,'816','新训练 epoch',TEAL),(860,'117','逐模型完整验证图',WINE)]:text(g,x,259,n,68,c,True);text(g,x,302,l,24,GRAY)
    bullets(g,[('方法实现','共享编码器、独立 MIL 分类塔、三尺度检测、C2/P3 分割融合。'),('实验论证','三种子权重对照、完整末轮复核、条件 bootstrap 与负结果。'),('实际交付','冻结模型、三份预测、官方检查、交互平台与真实操作视频。')],y=361,step=69,size=22)
    caption(r,'816 = 12×24 + 4×24 + 3×24 + 6×60；不包含历史课程检测预训练。')

    plot('固定划分与冻结顺序保护评估边界','01 / 问题与数据','训练、验证选型、隐藏测试导出具有不同职责。','evaluation_workflow',
        '468 train / 117 val / 65 test；隐藏测试精度未知，未参与模型或参数选择。',
        '有标签课程图像共五百八十五张，固定为四百六十八张训练和一百一十七张验证。验证集支持开发与选型，因此汇报结果是开发验证表现。选定并冻结权重后才导出六十五张隐藏测试图的预测，官方格式通过不能替代隐藏精度。','research/20261205/data_audit.json')
    plot('数据支持不均衡，平均分需要逐类解释','01 / 问题与数据','图像正例数量与实例数量衡量不同层次的支持。','data_support',
        '统计读取 data_audit.json；未加入外部数据；图像与实例不能混作独立重复数。',
        '同一固定划分下，不同类别的图像正例与实例支持差异明显。少数类别的结果更容易波动，所以后续给出十类指标和真实误例。跨划分未检出字节重复或预定感知哈希近重复，但地理相邻与裁剪相关性仍未知。','research/20261205/data_audit.json')

    r,g=new('模型总览：一套共享特征支持三种输出','02 / 方法','一次共享编码；三个任务头保留各自监督。',['src/yolo_joint.py','src/yolo_joint_loss.py'],
        '概念图展示单一共享的 YOLO11s 骨干与颈部网络，后接分类、检测和分割三个任务头。分类与检测的分类塔初始化来源相同，但参数存储独立。此图是经核对的 AI 方法示意，下一页给出源代码对应的精确连接。')
    image(g,B/'assets/architecture_ai_corrected.png',76,185,1128,380);caption(r,'AI 辅助方法示意，不是真实样本或测量结果；精确结构见下一页与源码。')

    r,g=new('精确结构：独立任务头，共享可训练骨干','02 / 方法','总参数 9,892,503；可训练 9,892,487，剩余 16 个为 DFL 常量。',['src/yolo_joint.py','research/20261205/final_evaluation/metrics.json'],
        '共享编码器提供三尺度特征供分类和检测使用。分割头将一百二十八通道的 C2 与上采样的 P3 拼接，先映射为九十六通道，再上采样并映射到六十四通道和十一个语义通道。全部输出来自同一模型，不调用历史的三个独立任务模型。')
    node(g,62,308,205,98,'RGB 640×640','同一输入',GRAY);node(g,306,288,290,137,'共享 YOLO11s','backbone + neck',WINE);arrow(g,268,357,305,357)
    for yy,t,s,c in [(201,'P3 / P4 / P5 → MIL 塔','空间最大池化 → 10 logits',BLUE),(326,'P3 / P4 / P5 → 检测头','解码分类、边界框与 DFL',TEAL),(451,'C2 ⊕ ↑P3 → 分割头','256 → 96 → ↑ → 64 → 11',GOLD)]:
        node(g,702,yy,501,87,t,s,c);line(g,596,357,645,357,WINE,2);line(g,645,244,645,494,WINE,2);arrow(g,645,yy+43,701,yy+43)
    caption(r,'分类塔由检测 cv3 深复制初始化，随后独立优化；⊕ 表示按通道拼接。')

    r,g=new('联合优化：三个任务都回传同一共享参数','02 / 方法','3:1:2 是训练损失权重，与推理融合权重分别定义。',['src/yolo_joint_loss.py','src/train_yolo_joint.py','research/20261205/YOLO_PROTOCOL.md'],
        '最终运行使用分类、检测、分割权重三比一比二。检测损失内部仍有自身的框回归、分类与分布回归权重，因此三个外部系数不能直接解释为梯度占比。共享骨干梯度及真实联合一步参数更新均有执行记录，损失权重的效果仍必须通过受控实验判断。')
    text(g,76,246,'L = 3 Lcls + Ldet + 2 Lseg',39,WINE,True)
    table(g,64,280,1150,['任务','原始损失','关键设定'],[
        ['分类','BCE with logits','独立 MIL 图像头'],['检测','CIoU + BCE + DFL','内部 gain：7.5 / 0.5 / 1.5'],['分割','CE + present-class Dice','背景 CE 权重 0.25']],col=[.16,.38,.46],rowheight=51,fontsize=21)
    text(g,76,529,'共享参数梯度 = 3∇Lcls + ∇Ldet + 2∇Lseg；联合一步更新',25,DARK,True)
    caption(r,'系数不等于实际梯度贡献；AMP、梯度裁剪与优化器设置见附录。')

    r,g=new('推理机制：从同一模型读出互补证据','02 / 方法','网络权重冻结，输出变换不构成额外模型或重新训练。',['src/yolo_postprocess.py','src/inference.py'],
        '分类读出融合原 MIL logits 与检测分类塔的空间最大 logits。分割读出继续使用原始 MIL 概率作为图像先验，并对背景增加偏置。图中两条路径必须区分，融合分类概率没有替代最终分割先验。')
    image(g,B/'assets/readout_ai.png',75,185,1130,380);caption(r,'AI 辅助机制示意；只解释已有固定配置，不把方法示意当作实验结果。')

    r,g=new('明确每个系数：训练权重与推理读出互不混用','02 / 方法','最终配置 β=0.75，α=0，γ=1，δ=1，温度 T=1。',['src/yolo_postprocess.py','artifacts/final_model_20261205_v2.json'],
        '分类输出为原 MIL logits 的四分之一加上检测空间最大 logits 的四分之三，再经过 sigmoid。分割前景加上原 MIL 概率的对数，背景加一，再进行 argmax 和原图尺寸恢复。检测先验系数 alpha 为零，保留检测原置信度；这些是验证阶段已选定并冻结的读出参数。')
    bullets(g,[('分类读出','p = sigmoid(0.25 zMIL + 0.75 maxspace zdet)'),('分割读出','q = sigmoid(zMIL)；z′fg = zfg + log q；z′bg = zbg + 1'),('输出恢复','在输入画布 argmax，再去除 letterbox 并恢复原图 mask。'),('检测保持原评分','α=0：不使用图像分类概率给检测置信度再加权。')],y=222,step=83,size=24)
    caption(r,'精确实现以 src/yolo_postprocess.py 为准；没有向已冻结模型补做新搜索。')

    r,g=new('实验设计：25 个完整运行，保留 best 与 last','03 / 实验设计','同一研究内比较配对种子；跨架构比较保留初始化与预算差异。',['research/20261205/PROTOCOL.md','research/20261205/YOLO_PROTOCOL.md','research/20261205/user_scope_stop_execution.json'],
        '权重研究完成四种配方、三个配对种子的十二个固定二十四轮运行。性能配方研究包含四个探索和三个确认运行；共享 YOLO 完成两种权重、三个种子的六个六十轮运行。所有完成运行的最佳与固定末轮都独立重算，取消项不计作失败训练。')
    table(g,60,209,1160,['研究','运行数','预算','可支持的判断'],[
        ['A · FCOS 权重 2×2','12','每 run 24 轮','111 / 112 / 311 / 312 × 3 种子'],['B · 配方探索','4','每 run 24 轮','seed 42 探索，不作完整重复结论'],['B · 配方确认','3','每 run 24 轮','none 共 3 种子，rot90 共 2 种子'],['C · 共享 YOLO','6','每 run 60 轮','111 / 312 × 3 种子']],col=[.25,.1,.18,.47],rowheight=58,fontsize=20)
    text(g,73,543,'总计 816 个新训练轮次；所有已完成 best / last 均经独立 CPU 全量验证。',23,WINE,True)
    caption(r,'HSV、分割加权、rot90_seed44 已按用户范围调整取消，n=0 / 未完成不填性能值。')
    plot('完整训练轨迹揭示三个任务的收敛差异','03 / 实验设计','60 轮正常完成；第 28 轮是单一完整 checkpoint，而非任务峰值拼接。','training_metrics',
        '最终源 run 的原始 GPU 逐轮验证；未应用最终推理融合，纵轴局部放大。',
        '源运行正常训练到第六十轮，最终选用第二十八轮的一整组模型参数。检测和分割的最优时间并不相同，因此不能分别取每个任务的峰值组成不存在的模型。曲线使用原始逐轮日志，无平滑，最终冻结后的 CPU 成绩在下一页报告。','outputs/research_20261205_yolojoint_loss312_s44/history.csv')

    r,g=new('主要结果：同一冻结模型的完整验证','04 / 主要结果','117 图独立 CPU 复算，与选定候选的三项结果逐项一致。',['research/20261205/final_validation_audit.json','research/20261205/final_vs_old_bootstrap.json'],
        '最终冻结模型在完整一百一十七张验证图上获得分类一点零、检测零点九六八零四四和分割零点七八九三三六。对旧共享 FCOS 的系统比较三项均提高，但架构、初始化和训练预算同时变化，不能把差值归因于某个单独模块。全部成绩仍来自曾用于开发的固定验证集。')
    for x,v,l,c in[(65,'1.000000','分类 Macro-mAP',BLUE),(468,'0.968044','检测 mAP@0.5',TEAL),(862,'0.789336','前景 mIoU',WINE)]:text(g,x,264,v,46,c,True);text(g,x+2,304,l,22,GRAY)
    table(g,64,348,1150,['系统','分类','检测','分割'],[['旧共享 FCOS','0.983161','0.922979','0.747346'],['最终共享 YOLO','1.000000','0.968044','0.789336'],['差值','+0.016839','+0.045065','+0.041990']],col=[.37,.21,.21,.21],rowheight=49,fontsize=23,highlight=1)
    caption(r,'系统比较，非单因素消融；不与历史不同协议的单任务模型作直接因果比较。')
    plot('不确定性：报告条件区间，也说明其边界','04 / 主要结果','固定模型的配对图像 bootstrap 支持开发集点值差异。','bootstrap_delta',
        '2,000 次配对重采样；31 次缺至少一分类 GT 类；另保留 1,969 次全类支持敏感性结果。',
        '区间来自同一百一十七张图的两千次配对重采样，点表示最终系统减去旧系统。区间没有纳入选择模型的偏差、重新训练的变异或未知地理相关性。因此只能解释为给定模型和开发样本的条件证据，不能称为盲测、总体保证或新训练置信区间。','research/20261205/final_vs_old_bootstrap.json')
    plot('受控权重研究：固定末轮不支持 312 全面最优','05 / 消融与对照','A：FCOS 固定 24 轮，四种配方 × 三个配对种子。','loss12_last',
        '每点是一个种子；黑线为均值 ± 样本 SD；三项纵轴均局部放大，非显著性检验。',
        '先看预定固定末轮，三比一比二相对一比一比一的分类和分割均值略高，而检测略低。这里每个种子都可见，误差线表示样本标准差。三比一比二是一个折中候选，不能写成三任务同时稳定提升的最优权重。','research/20261205/loss_results/summary.json')
    plot('同一研究的 best 口径也暴露任务取舍','05 / 消融与对照','A 的 best 与固定 last 分开，避免选择性报告。','loss12_best',
        'best 为每 run 三任务均值选择的完整 checkpoint；不是逐任务各取最佳。',
        '同样的十二个运行，按预定三任务均值选出的完整最佳 checkpoint 呈现不同权衡。三比一比二相对一比一比一的检测均值提高，但分类和分割均值略低。最佳与末轮结论不完全一致，说明不能只截取有利的一种口径。','research/20261205/loss_results/summary.json')
    plot('共享 YOLO 三种子：分割收益较一致，检测有波动','05 / 消融与对照','C：同架构、同初始化、同 60 轮预算，比较 raw best。','yolo6_best',
        'raw best 尚未应用最终读出；312−111 均值约 +0.000212 / +0.000493 / +0.002948。',
        '共享 YOLO 的三种子对照中，三比一比二的分割在三个配对种子上都提高。检测仅一个配对种子提高，平均差值很小且波动明显。不能用最终选定模型经读出后的好成绩替换这里的原始训练对照。','research/20261205/yolo_results/summary.json')
    plot('固定第 60 轮复核，保留未胜出的种子','05 / 消融与对照','C 的完整 last 结果展示训练后期的实际稳定性。','yolo6_last',
        '每种配方 n=3；完整末轮复核，不因某个运行表现不利而删点。',
        '第六十轮是固定预算末轮，对每个运行都公平展示。三比一比二的检测结果仍有明显的种子差异。最佳权重的最终选型和训练末轮稳定性是两个问题，所以两套证据分别保留。','research/20261205/yolo_results/summary.json')
    plot('旋转配方只有部分重复，结论保持有限','05 / 消融与对照','none n=3、rot90 n=2；仅 seed 42 与 43 可以配对。','rotation_partial',
        '独立的 none_seed44 保留为未配对点；rot90_seed44 取消，不补零或补训练。',
        '已完成的旋转运行在分类和检测点值上较高，但分割存在下降。旋转只有两个种子，而对照有三个，不能按完整三对种子试验处理。取消运行没有结果，也不会为了图形对称而补做训练。','research/20261205/performance_results/summary.json')

    r,g=new('负结果同样保留，取消项不伪装成实验','05 / 消融与对照','既定探索未见可靠收益的方案没有进入最终模型。',['research/20261205/NEGATIVE_RESULTS.md','research/20261205/user_scope_stop_execution.json'],
        '检测图像先验的已试系数均没有提高对应固定模型的检测指标，因此最终 alpha 保持零。一次 BN 重估使三任务都下降，分割先验改用融合分类的提升低于预定继续门槛，两者都拒绝采用。HSV、分割加权和未完成旋转在范围调整后取消，不把取消写成无效结果。')
    table(g,60,207,1160,['方案','真实观察','决策'],[
        ['检测图像先验','α=.25 / .5 / 1 均低于对应 α=0','拒绝采用'],['训练集 BN 重估','Δ：−.002264 / −.010635 / −.005892','拒绝采用'],['融合分类作分割先验','分割 +.000220 < 预定 +.001 门槛','拒绝采用'],['HSV / 分割加权 / rot90_s44','取消或未完成；没有完整对照结果','不填分数']],col=[.27,.55,.18],rowheight=61,fontsize=20)
    caption(r,'每条负结果对应自己的固定 checkpoint 与探索范围，不能推广为该方法普遍无效。')
    plot('最终选型：在已有有限候选中权衡检测与分割','06 / 分析与讨论','13 个已验证候选；4 个三任务非支配点的分类 AP 均为 1。','candidate_frontier',
        '选 s44 / epoch 28；图中的横纵轴局部放大；不声称全局最优或重新搜索。',
        '图中非支配点对应检测与分割的实际权衡。第四十四种子第二十八轮比高分割的第五十九轮保留了更强检测，比检测更高的第四十三种子候选保留了更好分割。我们选定同一组完整参数并记录哈希，不合成三个不同任务的最优值。','research/20261205/main_frontier_review/summary.json')
    plot('逐类结果：船舶分割仍是主要短板','06 / 分析与讨论','高平均成绩不掩盖具体类别的失败。','classwise_heatmap',
        '十类完整指标；AP、AP50、IoU 定义不同，热图颜色不能解释为同一 pooled 指标。',
        '船舶的检测 AP 约零点八二八，分割 IoU 约零点五二五，明显低于多数场地类。车辆和飞机分割也低于总平均。分类各类 AP 接近一仍不能保证阈值分类和空间任务都正确，后续展示真实失败图。','research/20261205/final_evaluation/metrics.json')
    plot('检测 PR：类别差异比单个均值更有解释力','06 / 分析与讨论','使用全部已保存 PR 点，不平滑，不隐藏困难类别。','detection_pr',
        'IoU=0.5；图例给出每类 AP；PR 积分与 confidence=0.25 的操作点分开解释。',
        '所有十类的 PR 曲线均保留，船舶排序和召回相对较弱。平均 AP 是跨置信度排名的指标，而固定显示阈值下的 TP、FP、FN 反映实际操作点。不能把曲线整体积分直接当作平台某一阈值下的准确率。','research/20261205/final_evaluation/detection_pr.json')

    r,g=new('检测诊断：小目标与低分候选需要单独观察','06 / 分析与讨论','confidence=0.25、IoU=0.5：TP 628，FP 32，FN 36。',['research/20261205/final_evaluation/error_analysis.json'],
        '按照原始教师标注框面积分组，小目标召回为三十八个中三十一个，中目标为五百一十个中四百八十四个，大目标为一百一十六个中一百一十三个。三十六个漏检中，二十四个存在同类低分重叠候选，四个定位不足，八个没有相近证据。这些是保存后处理候选的诊断，降低阈值不保证净恢复二十四个目标。')
    table(g,62,207,570,['原始 GT 面积','TP / GT','召回'],[['< 32²','31 / 38','81.6%'],['32² 至 96²','484 / 510','94.9%'],['≥ 96²','113 / 116','97.4%']],col=[.44,.3,.26],rowheight=62,fontsize=22)
    for yy,v,t in[(249,'24','同类低分重叠候选'),(352,'4','同类框定位不足'),(455,'8','无相近候选证据')]:text(g,713,yy,v,48,WINE,True);text(g,808,yy-3,t,22,DARK)
    caption(r,'按原始标注框 w×h 分组，非 COCO area-specific AP；不是阈值可恢复数量。')

    for role,ident,title,claim,notes in[
        ('failure',526,'真实失败：船舶场景出现跨任务漏检','分类 ship=0.405 < 0.5；检测 TP=1、FN=9。','第五百二十六号验证图是保留的真实失败样本。船舶图像概率低于平台阈值，检测只匹配一个目标，分割也出现大量漏分。这是后验误例观察，不能仅凭该图证明某种因果机制，也不能当成整个类别的平均表现。'),
        ('complex',325,'复杂场景：多实例结果仍有漏检与边界误差','检测 TP=31、FN=1；该图前景 mIoU≈0.640742。','第三百二十五号验证图包含密集实例。检测在该固定操作点匹配三十一个目标并漏掉一个，分割边界也没有完全贴合真值。图中的拥挤标注是原有真实结果，保留全部实例，单图指标不能代替完整验证集的结果。'),
        ('success',214,'成功样本：三任务输出与空间真值一致','ground_track_field 图像概率 0.996237；仍以完整验证为主。','第二百一十四号验证图展示较清晰的田径场，分类概率高，检测和分割的主要区域与标注一致。该图也用于真实平台操作演示，只是一个展示样本，不能作为正式性能实验。成功与失败例均来自同一冻结模型的已保存验证结果。')]:
        r,g=new(title,'06 / 分析与讨论',claim,['research/20261205/final_evaluation/paper_examples/manifest.json','research/20261205/final_evaluation/error_analysis.json'],notes)
        image(g,R/f'final_evaluation/paper_examples/{role}_{ident}_spatial.png',58,189,535,372)
        image(g,R/f'final_evaluation/paper_examples/{role}_{ident}_classification.png',628,215,580,262)
        text(g,647,520,'左：检测 / 分割 GT 与预测；右：多标签分数',20,GRAY)
        caption(r,f'真实验证 ID {ident}；原始高清图随科研图源包保留；单图指标仅用于案例说明。')

    r,g=new('统一平台：真实上传、三任务展示与结果下载','07 / 系统与交付','实际浏览器录制使用同一冻结权重，视频 30.8 秒。',['delivery/supplement_20261209/platform_recording/provenance.json','src/app.py'],
        '平台已实际完成上传、共享模型推理、十类分数展示、检测与分割叠图和结果下载。此页截图来自真实浏览器记录，视频文件在交付目录中。单张图的零点二五三秒是本机热运行记录，不是速度基准或跨设备保证。')
    image(g,S/'platform_recording/05_detection_segmentation.png',55,193,705,366)
    bullets(g,[('01  上传图像','预览真实输入并执行统一推理。'),('02  检查三任务','10 类分数、检测框、分割图例。'),('03  下载结果','JSON 与原图尺寸 mask 打包。')],x=798,y=239,step=99,size=23)
    caption(r,'实际截图，不是 UI 示意；运行时延仅是已录制单图观测；MP4 保留可直接播放。')

    r,g=new('冻结后导出：65 图三份预测通过官方格式检查','07 / 系统与交付','冻结 SHA 固定；序列化读回也有独立验证。',['research/20261205/final_evaluation/submission_roundtrip/audit.json','delivery/research_20261205/predictions/','artifacts/final_model_20261205_v2.json'],
        '六十五张测试图使用同一冻结模型导出六十五条分类、六百六十三个检测框和八十七个分割类别区域。三个官方脚本实际返回零并通过格式检查。完整一百一十七张验证图的 JSON 读回指标和原生指标有量化微差，已单独记录；隐藏测试准确性仍未知，身份信息仍待确认。')
    for x,v,t,c in[(65,'65','分类记录',BLUE),(468,'663','检测框',TEAL),(865,'87','分割类别区域',WINE)]:text(g,x,258,v,64,c,True);text(g,x+2,300,t,24,GRAY)
    table(g,63,341,1150,['117 图验证口径','分类','检测','分割'],[['原生输出','1.000000','0.968044','0.789336'],['JSON 读回','1.000000','0.968024','0.789271']],col=[.37,.21,.21,.21],rowheight=58,fontsize=23)
    text(g,76,541,'官方三项：exit 0 / PASS（格式）；隐藏测试精度 UNKNOWN。',25,WINE,True)
    caption(r,'65 次共享前向；中性文件名已检查，正式身份命名仍待真实小组资料。')

    r,g=new('结论与边界：模型、证据与交付构成完整工作','08 / 结论','共享模型已获得较强开发验证表现，同时保留已知短板。',['delivery/FINAL_AUDIT.md','research/20261205/MODEL_SELECTION.md'],
        '我们完成了一个真正共享骨干的三任务模型及其可复现交付。权重对照没有证明某个配方普遍最优，船舶和小目标仍有实际失败，验证集开发偏差与数据地理相关性仍是限制。当前训练范围已经关闭，后续提交只需要补齐真实成员信息和正式命名，不为补齐计划继续训练。')
    bullets(g,[('完成的工作','同一模型联合训练，完整验证、受控对照、误例分析和真实平台。'),('获得的结果','Macro-mAP 1.000000 / mAP50 0.968044 / 前景 mIoU 0.789336。'),('保留的限制','开发集选型、共享初始化、有限种子；船舶与小目标仍是短板。'),('提交前待补','真实组号、成员、实际分工、指导教师，以及正式文件命名。')],y=227,step=83,size=24)
    caption(r,'已停止训练，不新增优化方案；附录提供定义、超参数、初始化与复现索引。')

    plot('附录 A：联合损失与原始任务损失的完整轨迹','附录 / 训练证据','完整日志保留，不用损失系数解释不同任务的实际梯度占比。','training_losses',
        '60 轮原始记录；首轮 AMP 跳过 3 步保留在日志中，不把批数写成全部成功更新。',
        '训练损失持续下降，验证联合损失较早进入平台期。原始任务损失的数量级不同，因此外部损失权重不能直接对应优化贡献。第一轮 AMP 跳步诊断仍保留，最终冻结状态张量均有限。','outputs/research_20261205_yolojoint_loss312_s44/history.csv')

    r,g=new('附录 B：三个正式指标的计算口径','附录 / 指标定义','完整图集累计后计算，明确排名、匹配与背景处理。',['src/metrics.py','research/20261205/final_evaluation/error_analysis.json'],
        '分类对十个类别分别计算平均精度再取宏平均，检测在零点五交并比匹配下一对一计算各类 AP，再取十类均值。分割用完整图集混淆统计计算各前景类 IoU，再取前景宏平均，背景不进入所报前景 mIoU。AP 是排名指标，固定阈值下仍可有错误。')
    bullets(g,[('分类 Macro-mAP','10 个类别各自的多标签 AP 宏平均；不是 top-1 accuracy。'),('检测 mAP@0.5','IoU=0.5、一对一匹配、101 点插值 AP；不是 mAP50:95。'),('分割前景 mIoU','原图尺寸混淆累计后计算 10 个前景类 IoU，排除背景。'),('操作点另报','分类阈值 .5：TP 157 / FP 1 / FN 4；AP=1 仍然有错漏。')],y=226,step=84,size=24)
    caption(r,'小目标召回使用原生 GT 框面积；条件 bootstrap 与训练重复的不确定性分别解释。')

    r,g=new('附录 C：初始化强，不能把全部收益归于新训练','附录 / 来源披露','未增加外部数据集；沿用既有课程检测初始化及其历史 COCO 预训练来源。',['artifacts/initialization/20261205_yolo_course/PROVENANCE.md','research/20261205/evaluation_yolo_v2_initialization_only/metrics.json','research/20261205/final_source_raw/metrics.json'],
        '共享骨干与检测头沿用同一课程检测权重，历史来源包括 COCO 预训练，本轮没有下载新数据或新权重。零次联合训练时分类和检测就已经很强，分割头随机。六个新 YOLO 运行都以同一来源初始化，所以三种子是给定初始化条件下的联合训练重复。')
    table(g,60,211,1160,['状态','分类','检测','分割'],[['零次联合训练初始化','0.998665','0.957933','0.001389'],['最终源 checkpoint（raw）','0.997059','0.968044','0.784745'],['最终冻结推理读出','1.000000','0.968044','0.789336']],col=[.37,.21,.21,.21],rowheight=61,fontsize=22,highlight=2)
    lines(g,76,498,['raw 分类没有超过初始化；最终分类 AP=1 包含推理读出贡献。','三个种子不代表三个独立的课程检测预训练。'],23,GRAY,40)
    caption(r,'初始化检测课程 run 80 轮；best 剥离 epoch=-1，CSV 第 79 轮匹配仅作来源推断。')

    r,g=new('附录 D：十类完整结果，保持可复核精度','附录 / 逐类指标','类别顺序与官方 JSON ID 1–10 保持一致。',['research/20261205/final_evaluation/metrics.json'],
        '此页保留完整十类的分类 AP、检测 AP50 和分割 IoU 数值。正文只突出主要短板，此处便于评审逐项检查。显示小数经过四舍五入，精确值保存在原始指标 JSON。')
    names=['airplane','ship','storage_tank','baseball_diamond','tennis_court','basketball_court','ground_track_field','harbor','bridge','vehicle']
    rows=[[f'{k+1}  {names[k]}',f"{m['classification'][k]['AP']:.6f}",f"{m['detection'][k]['AP50']:.6f}",f"{m['segmentation'][k]['IoU']:.6f}"]for k in range(10)]
    table(g,62,188,1150,['ID / 类别','分类 AP','检测 AP50','前景 IoU'],rows,col=[.4,.2,.2,.2],fontsize=18,rowheight=34)
    caption(r,'精确指标源：research/20261205/final_evaluation/metrics.json。')

    r,g=new('附录 E：最终源运行的训练配置','附录 / 可复现设置','固定 640 输入、batch 4、seed 44；源运行 60 轮，冻结第 28 轮。',['research/20261205/YOLO_PROTOCOL.md','research/20261205/final_evaluation/metrics.json'],
        '训练采用 AdamW 和余弦学习率调度，共享编码器、检测分类塔和分割头使用不同学习率。输入为六百四十像素，批量四，AMP 与梯度裁剪开启。硬件是八 GB 的 RTX 4060 Laptop GPU；这里没有添加新训练或新的超参数方案。')
    table(g,62,203,1150,['参数','设定','参数','设定'],[['优化器','AdamW','weight decay','1e−4'],['共享学习率','1e−5','检测 / MIL 学习率','1e−4'],['分割头学习率','1e−3','cosine 最低比例','0.03'],['训练权重','3 / 1 / 2','梯度裁剪','5'],['增强','H/V 翻转 + rot90','精度策略','AMP'],['硬件','RTX 4060 Laptop 8GB','框架','PyTorch 2.11 + cu128']],col=[.24,.26,.26,.24],fontsize=20,rowheight=50)
    caption(r,'完整配置、环境与源码快照随原始 run 保存；历史环境版本以逐 run 记录为准。')
    r,g=new('附录 F：四种配方探索完整保留','附录 / 配方探索','同一 FCOS 初始化、seed 42、640 输入、24 轮；每格只有一次运行。',
        ['research/20261205/performance_exploration/execution.json','research/20261205/confirmed_evaluations_v2/execution.json'],
        '第一阶段按旋转与 EMA 的二乘二设计完成四个配方，表内为各运行完整最佳权重的独立 CPU 复算。EMA 衰减为零点九九五，单独 EMA 和旋转叠加 EMA 都没有在三任务上同时超过对应对照。只有一个种子，不能做稳定性或显著性推断，后续旋转部分重复已在正文完整展示。')
    confirmed=read(R/'confirmed_evaluations_v2/execution.json')['results'];lookup={z['run_name']:z['raw_metrics']for z in confirmed}
    study_rows=[]
    for name,lab in [('none','None'),('rot90','Rot90'),('ema','EMA 0.995'),('rot90ema','Rot90 + EMA')]:
        z=lookup[f'research_20261205_perf_{name}_s42'];study_rows.append([lab,*[f'{z[k]:.6f}'for k in ['classification_map','detection_map50','segmentation_miou']]])
    table(g,62,208,1150,['配方（每格 n=1）','分类','检测','分割'],study_rows,col=[.37,.21,.21,.21],fontsize=23,rowheight=57)
    lines(g,76,526,['单独 EMA、叠加 EMA 均没有三任务同时占优；有限探索不代表普遍无效。'],22,GRAY)
    caption(r,'独立 CPU best 口径；与正文训练日志 GPU 口径存在已记录的微小数值差异。')

    r,g=new('附录 G：从权重到预测的复现入口','附录 / 复现索引','原始数据与历史成果保留，新增材料按日期版本化。',['README.md','delivery/FINAL_AUDIT.md','artifacts/final_model_20261205_v2.json'],
        '冻结权重、配置、完整验证输出和官方检查记录可以逐层追溯。新汇报只读取已经封存的数据，不改变模型和预测。交付包包含原生模板填充源、逐页讲稿、图源及本轮验收，旧版报告和真实演示视频继续保留。')
    table(g,62,206,1150,['对象','入口'],[['冻结权重','artifacts/final_model_20261205_v2/best_joint.pt'],['完整验证','research/20261205/final_evaluation/'],['受控对照','research/20261205/{loss_results,yolo_results}/'],['65 图与官方检查','delivery/research_20261205/predictions/'],['本轮图表与源文件','delivery/conference_20261210/'],['公开仓库','github.com/DakerDack/cv-finalproject-multitask']],col=[.25,.75],rowheight=51,fontsize=19)
    caption(r,'最终 SHA256：ed3fa02de9ceda5fcea0fb46994263e33e530754b32b10d6dbe8afbac5887aa4。')

    r,g=new('附录 H：参考文献与图形来源','附录 / 参考与诚信','以原始论文和官方实现为依据；不声称首创这些基础构件。',['delivery/conference_20261210/REFERENCES.md','delivery/conference_20261210/inputs/skill_sources.json'],
        '此处列出多尺度特征、FCOS、YOLO11、Dice 目标和 AdamW 的原始来源，完整链接已核对并随包保存。这些引用说明构件背景，不表示本项目复现了原论文全部实验。定量图由 SciPilot 和 Nature Figure 流程生成，方法示意由 GPT Image 技能指导，真实样本和截图不经 AI 合成。')
    entries=[('[1] Lin et al. Feature Pyramid Networks for Object Detection.','CVPR 2017 · 多尺度特征背景'),('[2] Tian et al. FCOS: Fully Convolutional One-Stage Object Detection.','ICCV 2019 · 历史共享基线背景'),('[3] Ultralytics. YOLO11 Documentation.','官方实现 · docs.ultralytics.com/models/yolo11/'),('[4] Milletari et al. V-Net. arXiv:1606.04797, 2016.','Dice 目标背景；本项目不是三维 V-Net'),('[5] Loshchilov & Hutter. Decoupled Weight Decay Regularization.','ICLR 2019 · AdamW')]
    for k,(ref,context)in enumerate(entries):text(g,68,218+k*68,ref,20,DARK,True);text(g,100,246+k*68,context,18,GRAY)
    caption(r,'图源：SciPilot / Nature Figure / GPT-Image2-Skill；完整引用和生成记录见 REFERENCES.md。')

    plan={'schema':'ppt-master.roundtrip-page-plan.v1','pages':[]};index=[]
    for p in pages:
        fixes={'src/yolo_joint_loss.py':'src/yolo_joint.py','src/train_yolo_joint.py':'scripts/train_yolo_joint.py','src/app.py':'app.py','artifacts/initialization/20261205_yolo_course/PROVENANCE.md':'artifacts/initialization/20261205_yolo_course/PROVENANCE.json'}
        p['sources']=[fixes.get(s,s)for s in p['sources']]
        stem=f"paper_{p['number']:02}";svg=stem+'.svg'
        E.ElementTree(p['root']).write(A/svg,encoding='utf-8',xml_declaration=False)
        (N/(stem+'.md')).write_text(p['notes']+'\n',encoding='utf-8')
        plan['pages'].append({'source_slide':p['source_slide'],'svg':svg})
        index.append({k:v for k,v in p.items()if k!='root'})
    (W/'page_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    (B/'slide_sources.json').write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')
    (B/'asset_sources.json').write_text(json.dumps(assetmap,ensure_ascii=False,indent=2),encoding='utf-8')
    (B/'答辩讲稿_38页.md').write_text('\n\n'.join(f"## {p['number']:02} {p['title']}\n\n{p['notes']}"for p in pages)+'\n',encoding='utf-8')
    roster='\n'.join(f"|{p['number']}|{p['source_slide']}|新副本填充|{p['title']}|{'；'.join(p['sources'])}|"for p in pages)
    (W/'plan.md').write_text('# 用户模板填充计划\n\n用户已明确授权自主完成 PPT；不增加技能自设审批。源页1封面，源页2正文；保留原生校徽、横栏和页脚。正文留白足以容纳论文结构，新内容均为源页副本。\n\n模块：讲者备注开启；配音关闭；对象动画关闭；原有转场保留；不新增自动播放。原页两页均为模板空白页，不作内容页交付。\n\n|输出页|来源页|状态|内容|事实来源|\n|---|---|---|---|---|\n'+roster+'\n',encoding='utf-8')
    print(json.dumps({'slides':len(pages),'assets':len(assetmap),'output':str(W)},ensure_ascii=False))

if __name__=='__main__':main()
