"""Generate the linked PDF, offline SVG reader and editable diagrams from one scene graph.

Use the host /usr/bin/python3 with PyGObject, PangoCairo and Cairo. Only the output of
architecture_trace.py is required. No images, original signals or weights are embedded.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import hashlib
import html
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cairo
import gi
gi.require_version('Pango','1.0')
gi.require_version('PangoCairo','1.0')
from gi.repository import Pango, PangoCairo

W,H = 1800,1120
INK, SUB, LINE, PAPER = '#122c41','#415b70','#c9d6df','#f7f9fa'
NAVY, BLUE, TEAL, VIOLET, AMBER, ROSE = '#14344a','#15599c','#006c67','#6647a2','#945000','#993e54'
WHITE = '#ffffff'
TINT = {NAVY:'#e9eff3',BLUE:'#e9f2fd',TEAL:'#e2f4f0',VIOLET:'#f0ecfa',AMBER:'#fff1dc',ROSE:'#fbeaf0'}
FONT = 'Noto Sans CJK SC'
MONO = 'DejaVu Sans Mono'
pages = []
cache = {}
scratch = cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32,1,1))


def layout(ctx,s,size,bold,mono):
    run = PangoCairo.create_layout(ctx)
    desc = Pango.FontDescription()
    desc.set_family(MONO if mono else FONT)
    desc.set_weight(Pango.Weight.BOLD if bold else Pango.Weight.NORMAL)
    desc.set_absolute_size(size*Pango.SCALE)
    run.set_font_description(desc)
    run.set_text(s,-1)
    return run


def width(s,size,bold=False,mono=False):
    key = (s,size,bold,mono)
    if key not in cache:
        cache[key] = layout(scratch,s,size,bold,mono).get_size()[0]/Pango.SCALE
    return cache[key]


def source(text):
    # Resolve line ranges against the checked-out revision, including nested class methods.
    file,_,target = text.partition('#')
    p = Path('white')/file
    if not p.is_file():
        p = Path('white/diagnostics')/file
    if not p.is_file():
        p = Path(file)
    assert p.is_file(),p
    if not target:
        return (p,1,None)
    node = ast.parse(p.read_text())
    for level in target.split('.'):
        node, = [child for child in node.body if getattr(child,'name',None)==level]
    return p,node.lineno,node.end_lineno


@dataclass
class Block:
    x:float
    y:float
    w:float
    h:float
    @property
    def l(self):return self.x,self.y+self.h/2
    @property
    def r(self):return self.x+self.w,self.y+self.h/2
    @property
    def t(self):return self.x+self.w/2,self.y
    @property
    def b(self):return self.x+self.w/2,self.y+self.h


class Page:
    def __init__(self,section,title,subtitle,refs,foot):
        self.items,self.refs,self.controls,self.blocks = [],[],{},[]
        self.id = len(pages)+1
        pages.append(self)
        self.title,self.section = title,section
        self.rect(0,0,W,H,PAPER)
        self.rect(0,0,W,8,TEAL)
        self.txt(54,46,'REALITYVIEW',23,NAVY,True,mono=True)
        self.txt(254,46,'V1.1    /    M 48    /    '+section,19,SUB,True)
        self.txt(1746,46,f'{self.id:02}   /   ARCHITECTURE     +     DATA FLOW',18,SUB,True,mono=True,anchor='end')
        self.txt(52,106,title,42,INK,True,limit=1680)
        self.txt(56,161,subtitle,22,SUB,limit=1680)
        self.line([(54,194),(1746,194)],LINE,2)
        self.rect(54,979,1692,58,'#e8eef2',r=5)
        self.rect(54,979,6,58,NAVY)
        self.txt(77,1008,foot,20,NAVY,True,limit=1645)
        src = []
        for item in refs.split():
            p,a,b = source(item)
            label = p.name+('  L%d–%d'%(a,b) if b else '')
            src.append(label)
            self.refs.append((p,a,b,item))
        self.txt(55,1073,'CODE',17,TEAL,True,True)
        self.txt(128,1073,'    /    '.join(src),17,SUB,limit=1390)
        self.txt(1746,1073,'REV  c096f7f',17,SUB,True,True,anchor='end')

    def rect(self,x,y,w,h,fill,stroke='none',r=0,lw=1.5):
        self.items.append(('r',(x,y,w,h,fill,stroke,r,lw)))

    def txt(self,x,y,s,size=20,col=INK,bold=False,mono=False,limit=None,anchor='start'):
        s = str(s)
        initial = size
        if limit:
            while width(s,size,bold,mono)>limit and size>13:
                size -= .5
            if size<min(initial,16) or width(s,size,bold,mono)>limit:
                print('TYPE',self.id,round(size,1),s)
        w = width(s,size,bold,mono)
        if anchor=='middle':x -= w/2
        if anchor=='end':x -= w
        assert x>=0 and x+w<=W+1 and 0<=y<H,(self.id,x,y,w,s)
        self.items.append(('t',(x,y,s,size,col,bold,mono,w)))

    def line(self,points,col=SUB,lw=2.6,arr=False,dash=False):
        self.items.append(('l',(points,col,lw,arr,dash)))

    def flow(self,a,b,*via,col=SUB,dash=False):
        pts = [a,*via,b]
        for (x,y),(u,v) in zip(pts,pts[1:]):
            assert x==u or y==v,(self.id,pts)
        self.line(pts,col,2.8,True,dash)

    def label(self,x,y,s,col=SUB,limit=450):
        self.txt(x,y,s,18,col,True,limit=limit,anchor='middle')

    def tag(self,x,y,s,col=TEAL):
        self.rect(x,y-10,6,21,col)
        self.txt(x+16,y,s,20,col,True)

    def block(self,x,y,w,h,key,title,lines='',col=BLUE,solid=False):
        for other in self.blocks:
            assert (x+w<=other.x or other.x+other.w<=x or y+h<=other.y or other.y+other.h<=y),(self.id,title,other)
        node = Block(x,y,w,h)
        self.blocks.append(node)
        self.rect(x,y,w,h,col if solid else WHITE,col if solid else LINE,9,1.6)
        self.rect(x+1,y+13,5,h-26,'#84dfcd' if solid else col,r=2)
        self.txt(x+20,y+25,key,17,'#a4e7e1' if solid else col,True,True,w-35)
        self.txt(x+20,y+56,title,24,WHITE if solid else INK,True,limit=w-36)
        if lines:
            rows = lines.split('|')
            inc = min(32,(h-82)/len(rows))
            assert inc>=22,(self.id,title,h,len(rows))
            for j,s in enumerate(rows):
                self.txt(x+20,y+76+inc*(.5+j),s.lstrip('~'),18 if s.startswith('~') else 20,
                         '#edf7fe' if solid else SUB,mono=s.startswith('~'),limit=w-38)
        return node

    def chain(self,y,h,nodes,gap=44,x=54,w=1692,connect=True):
        size = (w-gap*(len(nodes)-1))/len(nodes)
        blocks = [self.block(x+j*(size+gap),y,size,h,*row) for j,row in enumerate(nodes)]
        if connect:
            for a,b in zip(blocks,blocks[1:]):
                self.flow(a.r,b.l)
        return blocks

    def note(self,x,y,w,title,lines,col=NAVY,h=140):
        self.rect(x,y,w,h,TINT[col],r=6)
        self.txt(x+20,y+28,title,22,col,True,limit=w-38)
        for j,s in enumerate(lines.split('|')):
            self.txt(x+20,y+65+29*j,s,19,INK,limit=w-38)

    def table(self,x,y,widths,rows,high=52,align=(),mono=(),size=19):
        for j,row in enumerate(rows):
            assert len(row)==len(widths)
            self.rect(x,y+j*high,sum(widths),high,NAVY if j==0 else (WHITE if j%2 else '#eaf0f4'))
            u = x
            for k,(s,w) in enumerate(zip(row,widths)):
                right = k in align
                self.txt(u+w-14 if right else u+14,y+(j+.5)*high,s,size,
                         WHITE if j==0 else (TEAL if k==0 else INK),j==0 or k==0,
                         j>0 and k in mono,limit=w-28,anchor='end' if right else 'start')
                u += w


def overview():
    p = Page('SYSTEM    /    系统边界','从四路鱼眼和白模，到第三人称连续画面',
        '两种数据来源共用一套模型接口。蓝色表示几何，青色表示外观，紫色表示时序和解码，琥珀色表示监督，红色虚线表示独立研究分支。',
        'capture.py#run pair.py#build temporal.py#Temporal.forward real24_infer.py#replay',
        '阅读顺序    02–04 数据源与几何   /   05–12 模型内部   /   13–14 训练   /   15–16 开源修复器   /   17–20 验收与逐层核查   /   21–27 细节   /   28 全图')
    a = p.block(54,239,346,175,'01A   CARLA    /    02','同步模拟传感器','四光心、位姿、地图与车辆|原始目标 RGB 与实例标签|仅仿真数据进入训练',BLUE)
    b = p.block(54,474,346,175,'01B   REAL    /    04','实景冻结接入','标定、四路实拍、可用的历史扫描|估计位姿与可见场景|不更新模型参数',TEAL)
    c = p.block(500,239,342,175,'GEOMETRY    /    03','SR → 六个渲染目标','道路、静态层、车辆通用网格|当前帧与上一帧几何匹配|跟车机位 1280 × 720',BLUE)
    d = p.block(500,474,342,175,'APPEARANCE    /    07','鱼眼与自车状态','四路各 640 × 640 RGB|标定与角域控制采样|灯态三值加三个有效位',TEAL)
    e = p.block(956,302,366,278,'GENERATOR    /    05–12','自研时序网络 M','几何编码和四路观测|逐像素候选与方向上下文|历史对齐和门控更新|多尺度解码与细节注入|21,060,913 个学习参数',NAVY,True)
    f = p.block(1426,302,320,278,'DISPLAY    /    17','原始 RGB 序列','固定机位逐帧输出|保留未修复版本|画质、空间和时序分开验收|不回写感知或车辆控制',VIOLET)
    for j,y in enumerate([326.5,561.5]):
        p.line([(400,y),(452,y)],BLUE if j==0 else TEAL)
        p.flow((452,y),(500,y),col=BLUE if j==0 else TEAL)
    p.line([(452,326.5),(452,561.5)],NAVY,2.8)
    p.rect(446,438,12,12,NAVY,r=3)
    p.flow(c.r,(956,380),(897,326.5),(897,380),col=BLUE)
    p.flow(d.r,(956,506),(897,561.5),(897,506),col=TEAL)
    p.flow(e.r,f.l,col=VIOLET)
    p.flow((1236,302),(1040,302),(1236,240),(1040,240),col=VIOLET)
    p.label(1138,220,'仅保存上一时刻状态',VIOLET)
    g = p.block(54,755,440,171,'TARGETS    /    13','CARLA 原始监督','同机位 RGB、实例、标线和灯态|目标只参与损失和评估',AMBER)
    h = p.block(574,755,430,171,'OPTIMIZER    /    14','损失与权重更新','从四万帧最佳权重接续补训|验证和实景推理均关闭更新',AMBER)
    p.flow((54,356),g.l,(26,356),(26,g.l[1]),col=AMBER)
    p.flow(g.r,h.l,col=AMBER)
    p.flow((1049,580),(906,755),(1049,689),(906,689),col=AMBER)
    p.flow((1004,849),(1186,580),(1186,849),col=AMBER,dash=True)
    p.label(1096,884,'训练时反传',AMBER)
    p.label(978,668,'RGB + 辅助头',AMBER)
    i = p.block(1289,755,457,171,'OFFLINE ONLY    /    15–16','Difix 或 Fixer','可读取已封存的单帧 RGB|研究分支，未串入主线和补训',ROSE)
    p.flow(f.b,(1586,755),col=ROSE,dash=True)
    p.label(1430,682,'独立调用预训练权重',ROSE)


def acquisition():
    p = Page('DATA    /    仿真','CARLA 同步采集与训练配对',
        '每段 100 帧、10 Hz。仿真器给出同刻的结构、图像和标签。监督目录与 model_input 读取的八项数据分离。',
        'side/capture_side.py#record capture.py#lut signals.py#run multi_pair.py#process audit.py#audit',
        '核查边界    逐帧检查 frame、纳秒时间、相机相对位姿及数据摘要。目标 RGB、深度和实例分割均不能用于生成当前帧几何。')
    n = p.chain(221,158,[
        ('01   MAP + RIG','几何与轨迹','道路、资产、车辆变换|光心与姿态取自 rig',BLUE),
        ('02   WORLD.TICK','同步时钟','固定增量 0.1 s|预热帧不写入样本',BLUE),
        ('03   SNAPSHOT','锁定同一仿真帧','传感器队列逐路对时|核验挂载矩阵与灯态读回',BLUE),
        ('04   RAW','只读原始样本','每帧独立存储原图与变换|配对失败保留原始证据',NAVY)])
    p.line([(1720,379),(1720,410),(28,410),(28,900.5)],SUB,2.2)
    for j,(col,entries) in enumerate([
        (TEAL,[('20 RGB FACES','四路独立光心','每路五面 480²，视场 93°'),
               ('LUT','等距圆盘重采样','选主面，盘外无效，转 RGB'),
               ('FISH','四路鱼眼','4 × 640 × 640 × 3 · uint8'),
               ('INPUT    /    07','共享视觉编码','前、后、左、右顺序固定')]),
        (BLUE,[('WORLD + TRACKS','地图与车辆姿态','按地面中心修正模型原点'),
               ('SNAPSHOT','构建 SR 快照','自车前左上坐标和跟踪号'),
               ('RENDERER','白模光栅化','六路几何与历史有效位'),
               ('INPUT    /    06','几何编码','由几何、灯态和坐标构造')]),
        (VIOLET,[('WITNESS','车尾灯近景见证','每车独立裁剪 60 × 280'),
                 ('SIGNALS.SAMPLE','分通道光学读数','制动、左转、右转及有效性'),
                 ('EGO / ACTORS','区分自车和周车','自车仅用自身请求与见证'),
                 ('SPLIT    /    06 + 13','灯态分流','自车送输入，周车留给监督')]),
        (AMBER,[('FOLLOW RGB','原生跟车机位','后 8 m、上 6 m、下俯 21°'),
                ('GT + SEG + DEPTH','监督文件','原图、实例编码、目标深度'),
                ('ASSOCIATION','首帧实例身份关联','评估可见灯区和真实标线'),
                ('TARGET    /    13','标签和原图','送入损失及只读核验')])]):
        y = 441+j*134
        b = p.chain(y,115,[(*entry,col) for entry in entries],gap=50)
        p.flow((28,b[0].l[1]),b[0].l,col=col)
    # The bus denotes one shared timestamp, not a dependency of geometry on the RGB payload.


def gbuffer():
    p = Page('DATA    /    SR → G-BUFFER','白模几何与上一帧可见性',
        '仿真世界由左手坐标转换到自车前、左、上。只有几何进着色器。第三人称目标为透视相机，水平视场 110°，主点 (640, 360)。',
        'geometry.py#snapshot geometry.py#Renderer scenery.py#compile_map pair.py#build',
        '重点    Z 是目标相机光轴深度。上一帧投影需要同一实例且深度吻合。白模画出的车形提供空间约束，最终 RGB 中的形状还要独立验证。')
    t = p.chain(221,156,[
        ('SR    /    VEHICLES','车辆与自车','通用轿车网格按三维尺寸缩放|跟踪号对应前后两帧',BLUE),
        ('MAP    /    STATIC','道路和静态层','道路三角形与标线、建筑、树|静态实例 ID 从 1024 起',BLUE),
        ('VS    /    NOW + OLD','双时刻顶点变换','同一顶点投到新、旧相机|使用深度测试确定前表面',NAVY),
        ('FS    /    EGL','六路并行输出','每张 720 × 1280|双帧缓冲轮换读写',TEAL)],connect=False)
    p.flow(t[0].b,(t[2].b[0],377),(t[0].b[0],406),(t[2].b[0],406),col=BLUE)
    p.flow(t[1].r,t[2].l,col=BLUE)
    p.flow(t[2].r,t[3].l)
    p.table(54,448,[100,163,197,530],[
        ('附件','字段','GPU 格式','像素含义与使用者'),
        ('RT0','z','R32F','Z > 0 有几何，单位米。无命中为 0。'),
        ('RT1','normal','RGBA16F','导数叉积后朝向相机，网络取前三通道。'),
        ('RT2','semantic','R16UI','0 未知，1 路面，2 车辆，3–11 静态类。'),
        ('RT3','instance','R32UI','地面 0，自车 1，周车从 2 起，静态层独立。'),
        ('RT4','backward','RG16F','上一帧像素位置减当前像素位置，失效写 0。'),
        ('RT5','attributes','RGBA8UI','灯区、标线类型、覆盖率、有效性位标志。')],high=59,mono=(0,1,2))
    p.txt(55,907,'RT5 / flags     bit 0  几何有效      bit 1  历史有效      bit 2  特定标线命中',20,BLUE,True)
    p.txt(55,942,'着色器只标记车辆灯区的位置。自车的实测开关状态在载入网络时单独加入。',19,SUB)
    a = p.block(1110,450,636,148,'REPROJECT    /    PREV','旧相机坐标 → 上一帧像素','p′ = f · prev.xy / prev.z + (640, 360)|前一实例存在，prev.z > 0.1，投影落在画面内',VIOLET)
    b = p.block(1110,640,636,148,'TEST    /    LAST ID + Z','遮挡与新露出检查','旧 ID 匹配，深度差 < max(0.04 m, 0.006 × prev.z)|不通过则不使用上一帧状态',VIOLET)
    c = p.block(1110,830,636,118,'COMMIT    /    RT4 + RT5','位移与有效性同时输出','位移为零可表示静止，须另读历史有效位。',VIOLET)
    p.flow(t[3].b,(t[3].b[0],450),col=VIOLET)
    p.flow(a.b,b.t,col=VIOLET)
    p.flow(b.b,c.t,col=VIOLET)
    p.flow((1110,889),(1044,775),(1077,889),(1077,775),col=VIOLET)


def reality():
    p = Page('DATA    /    REAL → M','实景接入如何保持因果性',
        '以 ParkOcc 露天道路的 road08 接口为准。实拍没有第三人称原图监督，公开位姿、当组留出扫描和以后时刻只能在回放封存后核验。',
        'outdoor24.py road24.py#Scene street_fit.py#prepare street_replay.py#render real24_infer.py#calibrated_model',
        '其他入口    AVM-SLAM 的无点云路径主要依靠标定、近地运动与有限几何。它没有获得同等的停车车身和全场深度，不能直接等同于此接口。')
    p.tag(54,224,'A    本时刻原始镜头与真实有效域',TEAL)
    p.tag(650,224,'B    只用已经完成的扫描',BLUE)
    p.tag(1246,224,'C    共享相机与冻结网络',VIOLET)
    for col,x,v in [(TEAL,54,[
        ('OCAM    /    RAW','四路原始图与镜头标定','逐镜头核对时间和数据摘要|按角度多项式反投影，标记车身遮挡'),
        ('LENS    /    DOMAIN','重映射成水平等距鱼眼','保留 4 × 640 × 640 有效域|只在可核实的有效半径内采样'),
        ('IMAGE    /    EVIDENCE','当前帧可以提供的几何证据','近地纹理校正、标线亮带和植被线索|停车锚点和静态物体从复核时刻启用'),
        ('FULL RGB    /    INPUT','原始颜色单独保留','四路 RGB 直接进入相机编码器|未测灯态用三个零值加三个无效位')]),
        (BLUE,650,[
        ('ICP    /    POSE','相邻已完结扫描估计运动','平面点到面 ICP，按真实时间外推|重复扫描不更新，近地纹理只做有界修正'),
        ('WORLD    /    GEOMETRY','历史回波构造路面和路侧','低位回波支持路面，半米体素记录穿越|保留已证实的树冠高度和树下间隙'),
        ('TRACKS    /    FIT','车辆、街道与标线核验','通用车壳做有界平面刚体拟合|尺寸固定，不拿后续观测回填过去'),
        ('RENDER    /    WITHHOLD','固定机位生成六路缓冲','待定代理先参与遮挡，再清空命中处|深度、法线、语义、实例、位移和属性')]),
        (VIOLET,1246,[
        ('SEAL    /    READ ONLY','锁定模型共同输入','核对 rig、曝光时刻、有效域和重置点|核对 SR、鱼眼、几何与源文件摘要'),
        ('CALIBRATED SURROUND','替换相机相关缓冲','保留每个学习参数，按真实 rig 重建网格|粗细采样和方向表共同限制在有效域内'),
        ('FROZEN    /    FULL','按时间递推全片','同段初始状态相同，断流清空历史|写出未修复 RGB，记录输入与权重摘要'),
        ('POST ONLY    /    17','输出封存后独立核验','留出扫描、以后曝光和稳定近地点|无法验证的车顶或遮挡后区域标为未知')])]:
        blocks = [p.block(x,255+j*182,500,149,*row,col) for j,row in enumerate(v)]
        for a,b in zip(blocks,blocks[1:]):
            p.flow(a.b,b.t,col=col)
    p.flow((554,693.5),(650,693.5),col=TEAL)
    p.flow((1150,875.5),(1246,329.5),(1198,875.5),(1198,329.5),col=BLUE)
    p.flow((304,950),(1246,368),(304,966),(1222,966),(1222,368),col=TEAL)


def network():
    p = Page('MODEL    /    FULL FORWARD','M 级时序生成器的完整前向路径',
        'Generator 继承 Temporal，在 observe、refine 与 RGB 头处使用完整实现。张量标注为 C × H × W，省略连续时间轴 T，四路合并时单独标明。',
        'generator.py#Generator temporal.py#Temporal.forward fit_data.py#to_device',
        '主要汇合处    144 + 97 = 241 通道进入 fuse。当前特征和历史各 144 通道组成 skip。四分之一尺度的细节通过门控进入末级解码器。')
    a = p.block(54,239,295,148,'GEOMETRY   /   06','24 通道几何','~24 x 720 x 1280|含自车灯态与坐标',BLUE)
    b = p.block(410,239,299,148,'STEM','近场几何 near','~96 x 180 x 320|保留精细结构',BLUE)
    c = p.block(776,239,303,148,'DOWN','查询特征 q','~144 x 90 x 160|兼作匹配查询',BLUE)
    d = p.block(1169,239,264,148,'FUSE   /   10','观测融合 x','~241 -> 144|90 × 160',NAVY,True)
    e = p.block(1490,239,256,148,'TIME   /   10','历史更新','~144 x 90 x 160|输出状态 h',VIOLET)
    for u,v in zip([a,b,c,d],[b,c,d,e]):
        p.flow(u.r,v.l)
    f = p.block(54,477,295,162,'FISH   /   07','四路彩色观测','~4 x 3 x 640 x 640|四个光心，共享编码器',TEAL)
    g = p.block(410,477,299,162,'ENCODER   /   07','双尺度特征','高分辨率 40 × 320 × 320|低分辨率 48 × 160 × 160',TEAL)
    h = p.block(776,477,303,162,'OBSERVE   /   08–09','多相机聚合','~97 x 90 x 160|匹配 + 方向环境 + 权重和',TEAL)
    i = p.block(1169,477,264,162,'SKIP   /   11','多尺度解码','~[x, h] -> d|144 × 90 × 160',VIOLET)
    j = p.block(1490,477,256,162,'RECURRENT','下一时刻','上帧 h 对齐后复用|切段或断流清空',VIOLET)
    p.flow(f.r,g.l,col=TEAL)
    p.flow(g.r,h.l,col=TEAL)
    p.flow(c.b,h.t,col=BLUE)
    p.flow(h.r,(1215,387),(1124,558),(1124,432),(1215,432),col=TEAL)
    p.flow((1345,387),(1345,477),col=VIOLET)
    p.flow((1520,387),(1400,477),(1520,435),(1400,435),col=VIOLET)
    p.flow(e.b,j.t,col=VIOLET)
    p.flow(j.r,e.r,(1771,558),(1771,313),col=VIOLET,dash=True)
    k = p.block(54,769,295,158,'NEAR   /   06','几何跳接','~96 x 180 x 320|取自 stem，跨尺度保留',BLUE)
    l = p.block(410,769,299,158,'DETAIL   /   09','各路细节回采','~18 x 180 x 320|沿用粗层选择与偏移',TEAL)
    m = p.block(776,769,303,158,'REFINE   /   09','门控注入几何','~258 -> 1   +   18 -> 96|near + inject(g × detail)',TEAL)
    n = p.block(1169,769,264,158,'UP4   /   11','末级融合','~240 -> 96|180 × 320',VIOLET)
    o = p.block(1490,769,256,158,'HEADS   /   12','两个输出头','RGB 3 通道|辅助监督 9 通道',NAVY,True)
    p.flow((442,387),(201.5,769),(442,433),(375,433),(375,711),(201.5,711),col=BLUE)
    p.flow(g.b,l.t,col=TEAL)
    p.flow(h.b,(655,769),(927.5,682),(655,682),col=TEAL)
    p.flow(l.r,m.l,col=TEAL)
    p.flow((349,811),(816,769),(375,811),(375,739),(816,739),col=BLUE)
    p.flow(i.b,n.t,col=VIOLET)
    p.flow((1209,639),(996,769),(1209,710),(996,710),col=VIOLET)
    p.flow(m.r,n.l,col=TEAL)
    p.flow(n.r,o.l,col=VIOLET)
    p.label(1505,706,'升采样、拼接和跳接见第 11 页',VIOLET)


def planes():
    p = Page('MODEL    /    INPUTS','八项输入如何组成几何编码',
        'model_input 的返回顺序为 fish、z、n、c、k、m、a、ego。送入模型时只改变布局、数值类型和归一化，目标 RGB 由另一读取器提供。',
        'fit_data.py#model_input fit_data.py#to_device temporal.py#Temporal.forward temporal.py#block',
        '容易混淆的地方    实例编号不直接当连续数值输入卷积。位移 m 独立用于上一帧回采，只有历史有效性进入 24 张平面。')
    p.table(54,223,[140,290,513],[
        ('通道数','生成方式','信号的含义'),
        ('2','Z > 0 及 log1p(Z) / 5','几何存在与压缩深度，空白区和黑色图像分开。'),
        ('3','c = 1，c = 2，c / 11','路面、车辆指示与静态语义编码。'),
        ('2','k = 1，ID 边界','自车标志，和上行、左列 roll 结果比较。'),
        ('3','zone > 0，= 5，= 6','任意灯区、车身左后灯区、右后灯区。'),
        ('2','paint / 3，coverage / 255','标线的种类与像素覆盖率。'),
        ('1','(flags & 2) > 0','上一时刻几何通过回采检查。'),
        ('3','normal 的前三通道','目标相机坐标系法线。'),
        ('6','自车灯区 × ego[0…5]','制动、左、右及各自有效位，仅落在自车灯区。'),
        ('2','x 和 y 的像素中心坐标','归一化坐标，横向和纵向各一张平面。')],high=55)
    p.note(54,810,943,'不经 stem 的独立输入',
           'fish 从 uint8 经 /127.5 − 1 后由四路共享编码器处理。|Z 和实例 k 还会参与粗细重投影。m 除以 (640, 360) 后用于历史采样。|相机外参在构造模型时绑定，实景角域由标定包装器维护。',BLUE,h=143)
    a = p.block(1090,223,656,141,'CONCAT   /   13 + 3 + 6 + 2','沿通道合并 24 张平面','T × 24 × 720 × 1280。T 表示同一段连续时刻。',NAVY,True)
    b = p.block(1090,404,656,149,'STEM.0   /   PIXEL UNSHUFFLE','每个 2 × 2 小块搬到通道维','T × 96 × 360 × 640，不丢弃子像素|通道展开后用局部卷积融合',BLUE)
    c = p.block(1090,593,656,158,'STEM.1 + STEM.2   /   83,232','提取近场几何 near','3 × 3 卷积块 96 → 48，再用步幅 2 将 48 → 96|输出 T × 96 × 180 × 320，另一路跳接到 refine',BLUE)
    d = p.block(1090,791,656,162,'DOWN   /   124,704','生成八分之一尺度 q','步幅 2 的 3 × 3 卷积块，96 → 144，输出 90 × 160|卷积块均为无偏置卷积、8 组 GroupNorm、SiLU',BLUE)
    p.flow((997,293.5),a.l,col=BLUE)
    for u,v in zip([a,b,c],[b,c,d]):p.flow(u.b,v.t,col=BLUE)


def fish():
    p = Page('MODEL    /    OPTICS','四个光心、两层特征与目标射线',
        '实际鱼眼来自各自光心。网络把四路折入批次共享编码器，随后再按镜头拆开，保留每台相机自己的投影关系。',
        'temporal.py#Surround.__init__ temporal.py#target_rays temporal.py#Surround.project_depth generator.py#Generator.observe',
        '坐标修正    当前投影按实际抽样下标再加 0.5 得到像素中心。8 倍网格从 4.5 开始，4 倍网格从 2.5 开始。采样统一 align_corners=False。')
    p.table(54,229,[186,115,135,115,137],[
        ('CARLA rig','前 x','右 y','上 z','yaw'),
        ('前 front','+2.48','0','0.85','0°'),
        ('后 rear','−2.48','0','0.85','180°'),
        ('左 left','+0.65','−1.14','1.15','−90°'),
        ('右 right','+0.65','+1.14','1.15','+90°')],high=52)
    p.txt(55,518,'单位为米。rig 用右正，内部三维点用左正。实景按实测外参重建。',19,SUB,limit=690)
    a = p.block(814,229,424,149,'FISH   /   MERGE T AND VIEW','合并时间与镜头维','4T × 3 × 640 × 640|PixelUnshuffle 2 → 12 × 320 × 320',TEAL)
    b = p.block(1314,229,432,149,'ENCODER.1   /   HIGH','高分辨率特征','卷积块 12 → 40，320 × 320|经 reduce 保留 18 通道供细节回采',TEAL)
    c = p.block(1314,425,432,119,'ENCODER.2–3   /   LOW','低分辨率特征','40 → 48，步幅 2，再接 48 → 48',TEAL)
    d = p.block(814,425,424,119,'AGGREGATE + CONTEXT','两种低分辨率用途','4T × 48 × 160 × 160 送匹配与方向表',TEAL)
    p.flow(a.r,b.l,col=TEAL)
    p.flow(b.b,c.t,col=TEAL)
    p.flow(c.l,d.r,col=TEAL)
    p.tag(54,594,'目标像素到等距鱼眼的几何投影    /    粗层、细层共用')
    p.chain(635,184,[
        ('01   PIXEL CENTER','目标射线','f = 640 / tan(55°)|v = (y − 360) / f|a = 21°，透视中心固定',BLUE),
        ('02   RAY × DEPTH','还原自车系三维点','r = (cos a − v sin a, (640−x)/f,|−sin a − v cos a)|P = (−8, 0, 6) + d × r',BLUE),
        ('03   RIG','切换到镜头坐标','减去各自光心并按 yaw 旋转|得到前向 F、右向 R、高度 H|仅接受 F > 0 的点',TEAL),
        ('04   EQUIDISTANT','归一化网格坐标','ρ = max(hypot(R, H), 10⁻⁶)|s = 2 atan2(ρ, F) / (πρ)|uv = (sR, −sH)',TEAL)])
    p.note(54,856,1692,'为什么同一目标像素会对应多处候选',
           '白模只给出近似表面。每路相机先沿同一目标射线投影四个深度假设，再用学习得到的二维偏移和局部特征匹配决定取样位置。',TEAL,h=97)


def attention():
    p = Page('MODEL    /    VIEW MATCHING','每个粗网格位置如何从 16 个候选中取证',
        '粗尺度为 90 × 160。每个位置有四台相机，各四个假设。另有第 17 个空候选，允许模型把部分或接近全部权重留空。',
        'temporal.py#Surround.project temporal.py#Surround.aggregate generator.py#Generator.observe real24_infer.py#CalibratedSurround',
        '空候选的含义    权重只保留前 16 项，求和可以小于 1。这是模型选择的观测权重，不能当成已经验证的可见性或置信概率。')
    a = p.block(54,225,370,172,'DEPTH    /    Z[4::8,4::8]','四个深度假设','有深度取 d = Z，否则 d = 60 m|d，d，0.66d，0.65 min(d, 15)|前两项共用深度但可独立偏移',BLUE)
    b = p.block(486,225,370,172,'PROJECT    /    UV','按四个光心投影','各候选都保留基础 uv|网格形状 T × 4 × 4 × 90 × 160 × 2|初步检查光轴前方',BLUE)
    c = p.block(920,225,368,172,'GRID    /    UV + Δ','有界修正与有效域','Δ = tanh(raw) × 16 / 320|每轴最大约 16 个鱼眼像素|修正坐标需在单位圆内',TEAL)
    d = p.block(1350,225,396,172,'SAMPLE    /    BILINEAR','回采各路低分辨率特征','4T × 48 × 160 × 160 输入|把 4 个假设折叠到高度|采样得到 4T × 48 × 360 × 160',TEAL)
    for u,v in zip([a,b,c],[b,c,d]):p.flow(u.r,v.l)
    e = p.block(54,473,370,170,'SCENE    /    LOW','全局场景描述','每路先做空间均值，再对四路平均|48 通道广播至 90 × 160|和几何 q 的 144 通道拼接',BLUE)
    f = p.block(486,473,370,170,'QUERY    /    170,736','预测偏移与候选偏置','卷积块 192 → 96，1 × 1 输出 48|重排为 4 路 × 4 假设 × 3|每组为 Δx、Δy 与分数偏置',BLUE)
    g = p.block(920,473,368,170,'LOGITS    /    MASK','相加并屏蔽','特征分数 + query 的第三项|无效位置分数填为 −10,000|按镜头与假设展平为 16 项',TEAL)
    h = p.block(1350,473,396,170,'MATCH    /    1,201','给采样特征打分','共享 1 × 1 卷积 48 → 24|SiLU 后再经 1 × 1 卷积 24 → 1|恢复四路四假设布局',TEAL)
    p.flow(e.r,f.l,col=BLUE)
    p.flow(f.r,g.l,col=BLUE)
    p.flow(f.t,c.b,(671,434),(1104,434),col=BLUE)
    p.flow(d.b,h.t,col=TEAL)
    p.flow(h.l,g.r,col=TEAL)
    i = p.block(920,726,368,178,'SOFTMAX    /    16 + NULL','空项固定分数 0','补 1 项再沿候选维归一化|只取前 16 个权重 w|剩余权重属于空候选',TEAL)
    j = p.block(486,726,370,178,'SUM    /    W × FEATURE','按权重汇合','四路、四候选一起加权求和|外观向量 48 维|权重和另存为 1 维',TEAL)
    k = p.block(54,726,370,178,'COARSE    /    97 CH','输出给融合层','48 维外观 + 48 维场景 + 1|场景分支还会加方向上下文|与几何 q 拼接，见第 10 页',NAVY,True)
    p.flow(g.b,i.t,col=TEAL)
    p.flow(i.l,j.r,col=TEAL)
    p.flow(j.l,k.r,col=TEAL)
    p.flow(e.b,k.t,col=BLUE)
    p.flow(d.r,(798,726),(1773,311),(1773,684),(798,684),col=TEAL)
    p.note(1350,726,396,'细层还需要哪些中间量','保留 w 和实际偏移 grid − uv。|细层按每台相机取最大权重假设，|沿用该假设的修正量。',VIOLET,178)


def detail():
    p = Page('MODEL    /    APPEARANCE','方向上下文与车身细节如何走不同路径',
        '方向表向场景分支提供相机环绕信息。细节路径借用粗层的选择，在更密的目标网格重新投影高分辨率鱼眼特征。',
        'generator.py#direction_lookup generator.py#Generator.context generator.py#Generator.observe generator.py#Generator.refine',
        '细节约束    无正深度、实例跨界或投影无效的位置不会注入该路细节。某路虽然选中一个假设，贡献大小仍取决于这一整路分到的总权重。')
    p.tag(54,227,'A    按视线方向补充上下文    /    90 × 160',TEAL)
    p.chain(258,169,[
        ('LOW    /    AVG POOL 4','每路压到 40 × 40','四路合成 6,400 个方向点|每个方向点 48 维|圆盘外的点不计入方向表',TEAL),
        ('DIRECTIONS    /    FP32','方向分箱','6,400 × 256 的固定映射|仰角 8 档 × 方位 32 档|求和除以有效点数',TEAL),
        ('ENV    /    SEAM','补边和目标方向采样','加一张分箱有效图，49 通道|左右各补一列变成 8 × 34|用 angular_grid 双线性回采',TEAL),
        ('ENVIRONMENT    /    2,352','只加到 scene 分量','无偏置 1 × 1 卷积 49 → 48|scene + context|局部匹配和权重和保持原值',NAVY)])
    p.tag(54,476,'B    由粗到细回采    /    180 × 320',BLUE)
    p.chain(508,167,[
        ('PER VIEW    /    ARGMAX','每台相机独立选择','按该路的 4 个权重取最大项|取对应偏移，两轴复制 2 倍|保留该路四项权重之和',BLUE),
        ('FINE RAYS    /    PROJECT','重新投影目标细网格','取 Z[2::4, 2::4] 生成深度组|按索引取出新 uv 并加偏移|无深度处拒绝回采',BLUE),
        ('VALID    /    INSTANCE','阻止跨实例注入','粗实例近邻放大后和细实例比较|同时检查正深度、相机前方|及修正坐标的有效域',BLUE),
        ('REDUCE    /    738','汇合四路高分辨率细节','40 → 18 通道，1 × 1 卷积|回采 × 该路权重和 × 有效位|求和得到 detail 18 × 180 × 320',TEAL)])
    p.tag(54,728,'C    解码端控制细节注入强度    /    近场几何保留残差路径',VIOLET)
    a,b,c = p.chain(759,160,[
        ('CONCAT    /    96 + 144 + 18','对齐三路特征','near、双线性放大的 up8 结果和 detail|沿通道拼接为 258 × 180 × 320',VIOLET),
        ('GATE    /    259','为每个位置预测一个门值','1 × 1 卷积 258 → 1，再取 sigmoid|同一位置的 18 个细节通道共享门值',VIOLET),
        ('INJECT    /    1,728','残差注入到 near','无偏置 1 × 1 卷积 18 → 96|near + inject(g × detail) → up4 的跳接',VIOLET)])
    p.flow((1668,675),(1668,759),col=TEAL)
    p.flow((1385,675),(578,759),(1385,703),(578,703),col=TEAL)


def history():
    p = Page('MODEL    /    CAUSAL STATE','对齐上一帧，更新唯一的时序状态',
        '网络按时间顺序处理同一段的 T 帧。状态为 1 × 144 × 90 × 160，传递的是特征。上一帧输出的 RGB 不会回灌输入。',
        'temporal.py#Temporal.warp_history temporal.py#Temporal.forward fit.py#check',
        '历史与监督使用两套基础网格    状态用 90 × 160 的 history_xy，训练时的残差比较用 720 × 1280 的 xy。归一化位移相同，像素中心随尺度变化。')
    a,b,c,d = p.chain(232,165,[
        ('RT4 + RT5    /    03','位移与历史标志','m / (640, 360) 得归一化偏移|取 4::8 的像素，检查 bit 1|读取上时刻 h 或首帧空状态',BLUE),
        ('WARP    /    1:8','按目标位置向前一帧查找','grid = history_xy + offset|双线性重采样，零位移精确直通|无效位置乘零，得到 p',VIOLET),
        ('GATES    /    746,784','重置门 r 与保留门 u','拼接当前 x 和对齐的 p|3 × 3 卷积 288 → 288|sigmoid 后平分为两个 144 维门',VIOLET),
        ('UPDATE    /    373,392','构造候选特征 v','先算 r × p，再与 x 拼接|3 × 3 卷积 288 → 144|经 tanh 得候选 v',VIOLET)])
    e = p.block(54,492,386,173,'FUSE    /    312,624','当前时刻的融合特征 x','q 144 和粗观测 97 拼成 241|卷积块 241 → 144|每帧先独立计算',TEAL)
    f = p.block(513,492,374,173,'CONCAT    /    SKIP','交给空间解码器','x 与本帧 h 按通道拼接|T × 288 × 90 × 160|两条路径都保留时刻顺序',NAVY,True)
    g = p.block(964,492,384,173,'HIDDEN STATE    /    144','按门值混合新旧信息','h = u × p + (1 − u) × v|u 大时倾向保留历史|u 小时倾向更新为候选',VIOLET)
    h = p.block(1424,492,322,173,'NEXT FRAME','保存 h 给下帧','跨调用仅传递末帧状态|遇到新片段、断流或重置|从零重新开始',VIOLET)
    p.flow(e.r,f.l,col=TEAL)
    p.flow(g.l,f.r,col=VIOLET)
    p.flow(g.r,h.l,col=VIOLET)
    p.flow(c.b,(c.b[0],492),col=VIOLET)
    p.flow(d.b,(1290,492),(d.b[0],455),(1290,455),col=VIOLET)
    p.flow(b.b,(987,492),(b.b[0],466),(987,466),col=VIOLET)
    p.flow(e.t,(959,397),(247,428),(959,428),col=TEAL)
    p.tag(54,718,'时间展开    /    片段内顺序递推，切段不继承',VIOLET)
    z = p.chain(762,158,[
        ('RESET','帧 t','p = 0|输入当前观测和几何',BLUE),
        ('H[t]','帧 t + 1','先把 h[t] 对齐|再混合本帧观测',VIOLET),
        ('H[t+1]','帧 t + 2','新露出区域|禁用不可靠历史',VIOLET),
        ('H[t+2]','帧 t + 3','返回 h[t+3]|全片回放继续传递',VIOLET),
        ('NEW CLIP','另一片段','p 重新置零|不共享状态',NAVY)],connect=False)
    for left,right in zip(z[:3],z[1:4]):p.flow(left.r,right.l,col=VIOLET)
    p.line([(1420,767),(1420,918)],ROSE,3,False,True)


def decoder():
    p = Page('MODEL    /    SPATIAL DECODER','多尺度主干如何把全局布局带回局部',
        '从左侧 skip 出发，经底部深层残差块，再沿右侧上采样。虚线是同尺度跳接，所有上采样都指定目标特征的确切尺寸。',
        'temporal.py#block temporal.py#Residual temporal.py#Temporal.forward generator.py#Generator.refine',
        '分辨率校验    45 行经 3 × 3、步幅 2、填充 1 后是 23 行。回到 45 行时按目标尺寸插值，直接把 23 乘 2 会和跳接错位。')
    x1,x2 = 54,1164
    left,right = [],[]
    for j,(key,title,desc,code,name,info) in enumerate([
        ('NEAR + DETAIL    /    09','refine 后的浅层几何','96 × 180 × 320，包含门控注入的鱼眼细节','UP4    /    373,824','240 → 96，再过 1 个残差块','输出 96 × 180 × 320，进入双头'),
        ('SKIP    /    10','拼接 x 与全段各帧 h','288 × 90 × 160，保留当前特征与历史','UP8    /    746,784','576 → 144 卷积块','输出 144 × 90 × 160，同时为 refine 供值'),
        ('MIDDLE    /    2,241,216','288 → 288，步幅 2','288 × 45 × 80，再过 1 个 288 维残差块','UP16    /    2,240,064','864 → 288 卷积块','输出 288 × 45 × 80，继续上采样')]):
        y = 226+j*182
        l = p.block(x1,y,582,138,key,title,desc,BLUE)
        r = p.block(x2,y,582,138,code,name,info,VIOLET)
        left.append(l)
        right.append(r)
        p.flow(l.r,r.l,col=BLUE,dash=True)
        p.label(900,y+44,['拼接 144 + 96','拼接 288 + 288','拼接 576 + 288'][j],BLUE)
        p.label(900,y+97,['跳接已注入细节','保留 1/8 尺度时序信息','保留中尺度空间信息'][j],SUB)
    p.flow(left[1].b,left[2].t,col=BLUE)
    p.label(339,384,'下采样后的几何另与观测、历史汇合，见 05',BLUE,limit=570)
    for j in [2,1]:
        p.flow(right[j].t,right[j-1].b,col=VIOLET)
        p.txt(1490,right[j].y-22,'双线性插值',18,VIOLET)
    base = p.block(54,781,760,164,'DEEP    /    13,442,688','288 → 576，步幅 2，串联两个残差块','576 × 23 × 40。这里约占 M 学习参数的 63.8%。|深层特征回到 45 × 80，再与 middle 拼接。',NAVY,True)
    p.flow(left[2].b,(345,781),col=BLUE)
    p.flow(base.r,(1455,728),(1455,863),col=VIOLET)
    p.label(1120,837,'双线性插值到 45 × 80',VIOLET)
    p.label(1120,898,'每个残差块为输入加两个连续卷积块',SUB,limit=560)


def heads():
    p = Page('MODEL    /    OUTPUTS','RGB 重建与九通道辅助监督',
        '两条输出分支共享 up4 的 96 通道特征。正式显示只使用 RGB。辅助头输出未归一化分数，训练时通过共享主干影响生成。',
        'generator.py#FineRGB temporal.py#Temporal.forward multi_train.py#supervised fit_data.py#supervision',
        '尺寸守恒    PixelShuffle(r) 把 r² 个通道搬到空间子像素。RGB 路径连续两次放大 2 倍，辅助路径一次放大 4 倍。')
    p.tag(54,225,'A    FineRGB    /    142,011 个参数',VIOLET)
    nodes = p.chain(260,176,[
        ('UP4    /    INPUT','共享特征','~96 x 180 x 320|3 × 3 卷积 96 → 144|保留原空间大小',VIOLET),
        ('RGB.UP','第一次放大','PixelShuffle 2 → 36 通道|SiLU 得到特征 x|~36 x 360 x 640',VIOLET),
        ('RGB.BODY','局部残差','逐通道 3 × 3 → SiLU|再用 1 × 1 混合 36 通道|x + body(x)',VIOLET),
        ('RGB.OUT    /    1','第二次放大','3 × 3 卷积 36 → 48|PixelShuffle 2 → 12|~12 x 720 x 1280',VIOLET),
        ('RGB.OUT    /    2','输出 RGB','逐通道 3 × 3 → SiLU|1 × 1 卷积 12 → 3|FP32 sigmoid → [0, 1]',NAVY,True)])
    p.flow((484,436),(948,436),(484,476),(948,476),col=VIOLET,dash=True)
    p.label(720,501,'36 通道残差直通',VIOLET)
    p.tag(122,552,'B    Auxiliary head    /    13,968 个参数',AMBER)
    a = p.block(54,590,372,159,'AUX.0    /    LOGITS','1 × 1 卷积','96 → 144，即 9 × 4²|输入来自同一 up4',AMBER)
    b = p.block(486,590,373,159,'AUX.1    /    SHUFFLE','一次放大到目标大小','PixelShuffle 4 → FP32|T × 9 × 720 × 1280',AMBER)
    p.flow((90,436),(90,590),col=AMBER)
    p.flow(a.r,b.l,col=AMBER)
    p.flow(b.r,(924,b.r[1]),col=AMBER)
    p.table(924,538,[155,239,428],[
        ('通道','像素级任务','训练时如何使用'),
        ('0–3','实例 4 分类','背景、自车、脚本周车 1 与 2。'),
        ('4','可见灯区','灯区是否存在，独立 BCE。'),
        ('5–7','灯态','制动、左、右，仅监督有效位置。'),
        ('8','标线','从目标语义及颜色筛出的标线。')],high=53)
    p.note(54,838,820,'辅助头与几何不是同一套实例编码',
           '辅助头监督只含四类。未追踪车辆在该分类项上截断梯度，|其原始 RGB 仍参与重建。静态场景 ID 不直接作为辅助类别。',AMBER,116)
    p.note(924,838,822,'前向还返回三个非图像结果',
           '最后一个历史状态、全分辨率反向网格和历史有效布尔图。|第一项跨窗口递推，后两项供训练残差或独立时序核验使用。',VIOLET,116)


def losses():
    p = Page('TRAINING    /    OBJECTIVE','训练信号怎样传回同一套权重',
        '下表是补训实际使用的损失。所有 RGB 误差基于 [0, 1]，评估时常换回 0–255。权重只乘一次，训练标签不进入前向输入。',
        'fit.py#loss gen_trial.py#structure gen_trial.py#paired multi_train.py#supervised side/train_side.py#step_loss',
        '强制隔离    目标 RGB 和标签仅供监督和评估使用。灯态配对的两段各自从空历史开始。没有配对的普通窗口将配对项置零。')
    p.table(54,226,[190,117,732],[
        ('项','系数','掩码、输入与计算'),
        ('重建','1.00','RGB 通道平均绝对误差，全图 + 0.4 × 车辆区 + 0.15 × 标线区。'),
        ('灯区细节','0.35','仅在可见灯区求 RGB 绝对误差均值。'),
        ('空间梯度','0.55','RGB 残差沿横、纵轴分别差分，两个绝对均值相加。'),
        ('实例','0.08','四类交叉熵，类别权重 [1, 6, 30, 15]。'),
        ('标线','0.04','辅助通道 8，二分类交叉熵，正样本权重 18。'),
        ('灯区','0.03','辅助通道 4，二分类交叉熵，正样本权重 300。'),
        ('灯态','0.025','通道 5–7，按有效位对三路亮灭做二分类交叉熵。'),
        ('时序','0.18','对齐前帧 RGB 残差后与本帧残差作差，排除不可信区域。'),
        ('局部结构','0.10','建筑或植被内部，双尺度 7 × 7 局部亮度与协方差相似度。'),
        ('配对变化','0.10','两段同轨迹、首辆周车有效灯态不同处，比较对应 RGB 残差。')],high=58,align=(1,))
    p.txt(55,908,'结构项按目标语义 3 与 9 选区，和输入语义编号分开使用。配对项累加制动、左灯与右灯。',20,SUB,limit=1040)
    p.txt(55,945,'时序项只保留有效历史、与前帧实例一致且远离当前灯区 11 × 11 邻域的位置。',20,SUB,limit=1040)
    a = p.block(1171,226,575,148,'FORWARD    /    T = 4 OR 2 + 2','RGB、九张分数图与回采网格','同窗预测先按监督组计算基础八项|双段配对窗口取两个基础损失的平均',NAVY)
    b = p.block(1171,418,575,148,'VALUE    /    FP32','合成一个标量','基础八项 + 0.1 × (局部结构 + 配对变化)|清空参数梯度后对总值执行反向传播',AMBER)
    c = p.block(1171,610,575,148,'GRADIENT    /    ADAMW','反传、检查与更新','全局梯度范数上限 1.0，非有限值停止|融合 AdamW，weight decay = 0.01',AMBER)
    d = p.block(1171,802,575,148,'CHECKPOINT    /    14','保存主网络和优化器状态','记录步数、随机种子、配置和数据摘要|训练、验证、回放相互隔离',TEAL)
    for u,v in [(a,b),(b,c),(c,d)]:p.flow(u.b,v.t,col=AMBER)
    p.flow((1093,492),b.l,col=AMBER)


def lifecycle():
    p = Page('TRAINING    /    CHECKPOINTS','哪些数据参与更新，哪些只参与选择与复测',
        '原四万帧训练从随机权重开始。这次补训加载其中第 10 轮的模型和优化器，继承 100,000 次更新，另设低学习率。横向为阶段顺序。',
        'multi_data.py#Windows side/dataset.py#replay_blocks side/train_side.py#train side/continue_side.py#start',
        '口径    补训新增 4,000 个独立训练帧。五轮共消费 60,000 帧次。原轨迹同组变体不拆散，Town05 只验证，Town10HD 仍然封存。')
    a,b,c,d = p.chain(230,171,[
        ('M24    /    SEED 4127','四万帧训练','400 段、320 个路线组|每轮 10,000 步，已跑 25 轮|使用修正后的采样坐标',BLUE),
        ('BEST10.PT    /    RESUME','第 10 轮最佳权重','恢复模型和 AdamW 两组动量|累计步数 100,000|保留原最佳和末轮文件',VIOLET),
        ('M25    /    5 ROUNDS','按组回放并接续','每轮 3,000 步，共 15,000 步|学习率按余弦下降|0.000020 → 0.000004',VIOLET),
        ('EVAL    /    5 CHECKPOINTS','逐轮验证并保留权重','累计更新 115,000 步|每轮完整回放原验证集和开发片|沿用同一网络和损失定义',NAVY,True)])
    p.tag(54,462,'数据拆分    /    每段 100 帧',BLUE)
    p.table(54,497,[252,140,495],[
        ('数据源','段数','与训练的关系'),
        ('原训练路线','400','按 64 个路线组一份，每轮读 80 段。'),
        ('侧方补充训练','40','左右各 20 段，每轮完整使用一次。'),
        ('侧方开发','2','左右各 1 段，仅用于候选权重打分。'),
        ('原 Town05','10','每轮检查整帧 MAE 与水平梯度 MAE。'),
        ('独立停车区','2','同一位置有车和空位，仅验收时使用。'),
        ('实景 / 封存图','0 更新','冻结实景复测，封存图不运行。')],high=55)
    p.note(54,903,887,'随机种子、同一配方与恢复动量都不能替代独立场景验收。','',BLUE,57)
    e = p.block(1030,481,716,145,'SAMPLER    /    T = 4','普通窗口连续四帧，灯态配对各两帧','每段划为 25 个窗口，配对窗口用相同时刻的两个条件|窗口内按时间前进，训练窗口之间从空状态重新开始',BLUE)
    f = p.block(1030,659,716,137,'SELECT    /    HELD OUT','先检查原场景，再按侧方车身选优','Town05 组合误差至多比基线上升 2%，通过者中取|左右开发片侧向车身 RGB 和双向亮度梯度误差之和最低者',AMBER)
    g = p.block(1030,829,716,130,'BEST15.PT    /    FINAL.PT','末轮同时入选，分存两份权重','452 段各回放两次，两个文件相同，不能算两次独立训练。',TEAL)
    p.flow(f.b,g.t,col=TEAL)
    p.flow((941,579),(1030,579),col=BLUE)
    p.flow((941,720),(1030,720),col=AMBER)
    p.flow((1141,481),(1141,401),col=BLUE)
    p.flow(d.b,(1746,725),(d.b[0],436),(1770,436),(1770,725),col=VIOLET)


def difix():
    p = Page('OFFLINE    /    NVIDIA DIFIX','Difix 的单帧条件扩散路径',
        '历史研究分支，未接入 M 的前向和补训。图示为本机原生 1280 × 720 配置，预训练参数共 1,290,967,879。内部逐级尺寸见第 21 页。',
        'difix_restore.py#build difix_restore.py#run difix_sequence.py#run fixer_trial.py#difix difix_review.py',
        '实现依据    Difix3D c76edc5 的 pipeline_difix.py、nvidia/difix 2b0c6fb 的 VAE 代码和配置。本机不传参考图，未给修复器几何、时序状态或真值。')
    p.tag(54,230,'已封存的单帧 RGB    /    图像路径',ROSE)
    a,b,c,d = p.chain(263,180,[
        ('INPUT    /    3 CH','读取 M 的原图','单图单批，种子 4127|图像预处理与数值归一化|没有历史帧输入',ROSE),
        ('AUTOENCODER KL','VAE 编码','下采样 8 倍，得到对角高斯|共享生成器从后验采样|缓存四级下采样前的激活',ROSE),
        ('LATENTS    /    4 CH','初始潜变量','乘缩放因子 0.18215|4 × 90 × 160|此管线跳过额外的初始加噪',ROSE),
        ('UNET2DCONDITION','一次条件去噪预测','图像潜变量、时间步和文本|经跨注意力 U-Net 预测 ε|输出 4 × 90 × 160',NAVY,True)])
    e,f,g,h = p.chain(531,170,[
        ('PROMPT    /    FIXED','固定短提示','remove degradation|CLIP tokenizer 编码|输入长度按 77 个位置处理',VIOLET),
        ('CLIP TEXT MODEL','文本条件','23 层、16 个头、宽度 1024|编码后 77 × 1024|guidance_scale 为 0，不做 CFG',VIOLET),
        ('TIMESTEP    /    199','时间条件','DDPM 调度器用显式步表 [199]|仅调用一次 U-Net|模型预测类型为 epsilon',BLUE),
        ('SCHEDULER.STEP','更新图像潜变量','使用本次 ε、时间步和输入潜变量|返回上一步样本|不再进入第二次迭代',ROSE)],connect=False)
    p.flow(e.r,f.l,col=VIOLET)
    p.flow(f.t,(1498,443),(f.t[0],481),(1498,481),col=VIOLET)
    p.flow(g.t,(1603,443),(g.t[0],508),(1603,508),col=BLUE)
    p.flow(g.r,h.l,col=BLUE)
    p.flow((1694,443),(1694,531),col=ROSE)
    i = p.block(54,788,481,151,'RGB    /    POSTPROCESS','还原可视 RGB','按图像处理器反归一化，得到单帧修复图|与 M 原图分文件保存，另做结构检查',ROSE)
    j = p.block(627,788,568,151,'DECODER    /    VAE SKIP','四级特征逆序接入','编码激活 × γ，经独立 1 × 1 卷积再逐级相加|使用随权重发布的 VAE LoRA，未在本项目更新',ROSE)
    k = p.block(1287,788,459,151,'LATENT SCALE','进入解码器','更新后的潜变量除以 0.18215|经 post_quant_conv 转给 VAE 解码层',ROSE)
    p.flow(h.b,(h.b[0],788),col=ROSE)
    p.flow(k.l,j.r,col=ROSE)
    p.flow(j.l,i.r,col=ROSE)
    p.flow(b.b,(841,788),(b.b[0],461),(464,461),(464,746),(841,746),col=ROSE,dash=True)
    p.label(656,766,'缓存的四级激活',ROSE)


def fixer():
    p = Page('OFFLINE    /    NVIDIA FIXER','Fixer 的图像分词器与单步 DiT',
        '独立候选，Built on NVIDIA Cosmos。使用 Cosmos Predict2 1.0.9 的 0.6B 配置，本机严格匹配后的去重参数为 674,325,472。第 22 页展开内部结构。',
        'fixer_backend.py#inference_code fixer_backend.py#fixer fixer_trial.py#benchmark',
        '实现边界    Fixer b39dfca，权重 ca20a25。单卡适配使用 PyTorch SDPA、Cosmos RMSNorm 与分半旋转编码，和原生容器的逐像素等价性未验证。')
    a,b,c,d = p.chain(232,184,[
        ('PIX2PIX TURBO','单帧预处理','RGB 归一化到 [−1, 1]|加入单帧时间轴 T = 1|B × 3 × 1 × 720 × 1280',ROSE),
        ('FAST TOKENIZER','编码并标准化潜变量','空间压缩 8 倍，16 通道|B × 16 × 1 × 90 × 160|sigma_data = 1',ROSE),
        ('PRECONDITION','缩放与时间嵌入','σ = 250 / 1000 = 0.25|t = σ / (1 + σ) = 0.20|送入 DiT 的图像为 0.8z',BLUE),
        ('PATCH EMBED','组成图像 token','16 通道再加一张零填充掩码|每块 1 × 2 × 2，68 → 1280|45 × 80 = 3,600 个位置',ROSE)])
    e,f,g,h = p.chain(505,177,[
        ('CONDITION    /    IMAGE','无文本提示','零向量序列 512 × 1024|fps 字段为 24，填充掩码为零|不调用实际 T5 文本编码',VIOLET),
        ('TIME + POSITION','时间调制与空间位置','时间条件进入 AdaLN 调制|低秩调制维度 256|位置使用三维 RoPE',VIOLET),
        ('BLOCK    /    20 HEADS','每层的三个残差子层','自注意力、条件交叉注意力|前馈层 1280 → 5120 → 1280|每步由门值调节残差',VIOLET),
        ('MINI TRAIN DIT    /    ×20','堆叠 20 个块','宽度 1280，每头 64 维|末层投影与反分块|输出 16 × 1 × 90 × 160',NAVY,True)],connect=False)
    p.flow(d.b,h.t,col=ROSE)
    p.flow(e.t,(962,505),(e.t[0],461),(962,461),col=VIOLET)
    p.flow(f.r,g.l,col=VIOLET)
    p.flow(g.r,h.l,col=VIOLET)
    p.flow((1199,416),(788,505),(1199,483),(788,483),col=BLUE)
    i = p.block(54,797,455,150,'OUTPUT    /    DISPLAY','还原图像','从 [−1, 1] 恢复至 [0, 1] 并截断|保留单帧结果，不写回基础网络',ROSE)
    j = p.block(602,797,531,150,'FAST TOKENIZER    /    DECODER','潜变量反标准化与解码','原生输出 720 × 1280，直接返回 RGB|当前配置关闭编码器到解码器的 VAE 跳接',ROSE)
    k = p.block(1226,797,520,150,'RECTIFIED FLOW    /    X0','一次得出干净潜变量','x₀ = 0.8z − 0.2 × DiT(0.8z, t, condition)|不走多步采样循环',BLUE)
    p.flow(h.b,(h.b[0],797),col=ROSE)
    p.flow(k.l,j.r,col=ROSE)
    p.flow(j.l,i.r,col=ROSE)
    p.flow(b.b,(1276,797),(b.b[0],439),(464,439),(464,738),(1276,738),col=ROSE,dash=True)
    p.label(886,762,'保留潜变量 z 参与流匹配公式',ROSE)


def checks():
    p = Page('VERIFICATION    /    EVIDENCE','如何判断结构正确、外观保留与跨帧稳定',
        '评估端只读已封存结果。相同样本、相机、重置条件和精度才可直接比较。实景缺少可靠对照的表面记为未知。',
        'lot_review.py#review real24_eval.py#evaluate appearance.py#analyze side_replay.py#street',
        '不要把低变化当成稳定    静止或模糊画面也可能变化很小。结合可见车轮、车身下缘、遮挡切换、输入依赖和连续时刻一起判读。')
    for j,(key,col,rows) in enumerate([
        ('A    仿真真值与同一车位',BLUE,[
            ('LOCK','锁定同一条轨迹','同车位有车和移走车辆|鱼眼和几何随真实场景同步变化'),
            ('ASSOCIATION','用实例真值确认对象','统计白模掩码与实例交并比|把几何错误和外观错误分开'),
            ('MAE + EDGES','检查车身内部结构','目标车辆 RGB 误差、同向边缘|对照移车前后的物体内外变化'),
            ('TEMPORAL','检查时序与接地','按白模位移对齐前帧残差|再看车轮、下缘和遮挡变化')]),
        ('B    实景留出证据',TEAL,[
            ('READ ONLY','固定回放条件','同一份镜头、标定、几何和时间|不向推理提供以后观测或标签'),
            ('SUPPORT','独立跟踪路面点','双向光流、遮挡过滤和位姿投影|排除断流、弱纹理与不稳定颜色'),
            ('HELD OUT','对照另一次曝光','当前原图、等距图与 M 输出|各自和共视点的留出观测比较'),
            ('UNKNOWN','限定结论适用范围','车顶、遮挡后方和无可比位置|不按路面分数推断是否正确')]),
        ('C    模型是否在利用输入',VIOLET,[
            ('PREFIX','因果性前缀检查','改动后两帧的全部来源|前两帧应保持不变'),
            ('FIXED','关闭学习偏移','保留投影，偏移项设为零|检查取样修正对画面的影响'),
            ('NO HISTORY','逐帧重置状态','每帧从空状态预测|区分当前观测和历史的作用'),
            ('NO FRONT','屏蔽前路观测','同时限制可用角域与输入值|变化大小只说明依赖程度')])]):
        x = 54+576*j
        p.tag(x,229,key,col)
        blocks = [p.block(x,260+n*180,540,148,*item,col) for n,item in enumerate(rows)]
        if j<2:
            for a,b in zip(blocks,blocks[1:]):p.flow(a.b,b.t,col=col)
        else:
            for n in range(3):
                p.label(x+270,424+n*180,'独立干预',VIOLET)


def ledger(trace):
    p = Page('REFERENCE    /    PARAMETERS','21,060,913 个学习参数分布在哪里',
        '从补训最佳权重核对全部参数形状。每个参数张量只统计一次。图中模块名与 state_dict 前缀一致，重复调用的共享模块不会重复计数。',
        'architecture_trace.py#check temporal.py#Temporal.__init__ generator.py#Generator.__init__',
        '另外 5 项是持久缓冲    xy、fine_rays、directions、counts 和 surround.rig。history_xy、粗 rays 和 angular_grid 在构造时重建。')
    groups = trace['groups']
    assert sum(groups.values())==21060913 and len(groups)==19
    first = [('stem','几何浅层'),('down','生成几何查询'),('surround.encoder','共享四路编码'),
             ('surround.query','偏移与候选偏置'),('surround.match','候选特征打分'),
             ('environment','方向特征映射'),('reduce','高分辨率细节压缩'),('gate','细节门值'),
             ('inject','细节残差注入'),('fuse','几何与观测融合')]
    second = [('gates','历史双门'),('update','时序候选'),('middle','中尺度卷积与残差'),
              ('deep','深尺度卷积与残差'),('up16','第一层解码'),('up8','第二层解码'),
              ('up4','浅层融合与残差'),('rgb','两级子像素解码'),('aux','九通道辅助分数')]
    assert len(set(dict(first+second)))==len(groups)
    for i,(title,items) in enumerate([('几何、环视和融合',first),('时序、空间主干与输出',second)]):
        x = [54,920][i]
        p.tag(x,232,title,[TEAL,VIOLET][i])
        rows = [('模块前缀','主要职责','参数','占比')]
        for k,name in items:
            v = groups[k]
            rows.append((k,name,f'{v:,}',f'{v/21060913*100:.3f}%'))
        p.table(x,268,[255,244,184,143],rows,high=51,align=(2,3),mono=(0,2,3),size=19)
    p.note(54,858,1692,'如何理解参数占比',
        'deep 包含步幅卷积和两个 576 通道的残差块，单独占约 63.8%。参数数量无法说明计算耗时、显存峰值、对画质的贡献或是否存在容量瓶颈。',NAVY,94)


def trace_pages(trace):
    for n in [0,1]:
        title = ['四帧前向逐层输出尺寸','全部学习参数张量的名称与形状'][n]
        summary = ['按真实 forward 的叶模块调用顺序排列。各组从上往下读。gates 和 update 每帧各调用一次。纯函数采样及拼接详见第 05–12 页。',
                   '按 named_parameters() 遍历，三列从左往右。卷积核为输出通道 × 每组输入通道 × 高 × 宽。一维值为通道数。'][n]
        p = Page('REFERENCE    /    TRACE' if n==0 else 'REFERENCE    /    STATE DICT',title,summary,
                 'architecture_trace.py#check generator.py temporal.py',
                 '核验方式    用 PyTorch meta 张量走过 T = 4 及随后携带历史的 T = 1 前向，并按 checkpoint 逐个核验尺寸。该核验不测速度或数值精度。')
        if n==0:
            rows = [(r['name'],r['output']) for r in trace['window']]
        else:
            rows = list(trace['weights'].items())
        assert len(rows)==[94,93][n]
        each = math.ceil(len(rows)/3)
        for j in range(3):
            data = [('#','module' if n==0 else 'parameter','shape')]
            for k,(name,shape) in enumerate(rows[each*j:each*(j+1)],j*each+1):
                data.append((f'{k:02}',name,'x'.join(map(str,shape))))
            p.table(54+j*570,215,([53,312,187] if n==0 else [53,336,163]),data,
                    high=22.65,mono=(1,2),size=15.5)


def difix_layers():
    p = Page('OPEN MODEL    /    DIFIX INTERNALS','Difix 内部的两种跳接',
        '上半部分是 VAE 缓存的编码器激活，下半部分是 Diffusers 条件 U-Net 各分辨率的残差连接。它们在不同位置起作用。',
        'difix_restore.py#build difix_restore.py#run',
        '代码定位    autoencoder_kl.py 的 my_vae_encoder_fwd 和 my_vae_decoder_fwd。pipeline_difix.py 的 prepare_latents 与 __call__。仅图示单图分支。')
    p.tag(54,227,'A    AutoencoderKL    /    真实配置含随模型发布的 rank 4 VAE LoRA，γ = 1',ROSE)
    p.table(54,260,[205,278,312,423,474],[
        ('图像相对尺度','下采样块输入缓存','1 × 1 跳接投影','与解码器相加的位置','张量变化'),
        ('1 / 1','128 × 720 × 1280','skip_conv_4    128 → 256','最后一级上采样块前','解码至 128 通道，再输出 3 通道像素。'),
        ('1 / 2','128 × 360 × 640','skip_conv_3    128 → 512','倒数第二级上采样块前','解码为 256 通道，恢复完整分辨率。'),
        ('1 / 4','256 × 180 × 320','skip_conv_2    256 → 512','第二级上采样块前','512 通道，继续放大 2 倍。'),
        ('1 / 8','512 × 90 × 160','skip_conv_1    512 → 512','mid_block 后、第一级上采样块前','VAE 潜变量为 4 通道，输出经逆序跳接。')],high=49)
    p.tag(54,547,'B    UNet2DConditionModel    /    下行每级 2 个 ResNet 子块，上行每级 3 个，注意力层读取 CLIP 条件',VIOLET)
    a = p.chain(585,133,[
        ('DOWN 1    /    5 HEADS','320 × 90 × 160','CrossAttnDownBlock2D',VIOLET),
        ('DOWN 2    /    10 HEADS','640 × 45 × 80','CrossAttnDownBlock2D',VIOLET),
        ('DOWN 3    /    20 HEADS','1280 × 23 × 40','CrossAttnDownBlock2D',VIOLET),
        ('DOWN 4    /    MID','1280 × 12 × 20','DownBlock2D → 跨注意力中层',NAVY)])
    b = p.chain(808,134,[
        ('UP 4    /    EPSILON','320 × 90 × 160','跨注意力，最终预测 4 通道 ε',ROSE),
        ('UP 3','640 × 45 × 80','跨注意力，上采样至 90 × 160',ROSE),
        ('UP 2','1280 × 23 × 40','跨注意力，上采样至 45 × 80',ROSE),
        ('UP 1','1280 × 12 × 20','UpBlock2D，上采样至 23 × 40',ROSE)],connect=False)
    for x,y in zip(b[:3],b[1:]):p.flow(y.l,x.r,col=ROSE)
    for i,(x,y) in enumerate(zip(a,b)):
        p.flow(x.b,y.t,col=VIOLET,dash=i!=3)
        p.txt(x.b[0]+18,764,'同尺度残差' if i<3 else '中层输出',17,VIOLET)


def fixer_layers():
    p = Page('OPEN MODEL    /    FIXER INTERNALS','Fast Tokenizer 与 MiniTrainDIT 的块内结构',
        '本机使用预训练 Fast Tokenizer 的 TorchScript 编码器和解码器。下图按 720 × 1280 输入展开，实际处理单帧，时长维为 1。',
        'fixer_backend.py#rotary fixer_backend.py#inference_code fixer_backend.py#fixer',
        '核查依据    tokenizer_fast.pth 中的编码和解码图、pretrained_fixer.pkl 中 202 项分词器状态，以及 Cosmos Predict2 的 text2image_dit.py。')
    p.tag(54,227,'A    图像分词器    /    编码后进入下方 DiT，得到 x₀ 后返回解码器',ROSE)
    a,b,c,d = p.chain(263,164,[
        ('WAVELET PATCHER','小波分块','空间两轴各压至四分之一|输入 3 通道变为 48 通道|卷积映射 48 → 128',ROSE),
        ('ENCODER    /    3 LEVELS','残差编码与降采样','三级宽度 256、512、512|每级两个残差块，首级后降采样|中层为残差、注意力、残差',ROSE),
        ('QUANT CONV    /    16 CH','标准化潜变量 z','卷积 512 → 16，1 × 1 再映射|按分词器均值和标准差规范化|16 × 1 × 90 × 160',ROSE),
        ('DENOISE    /    BELOW','进入 DiT 的输入','图像潜变量先乘 0.8|加零掩码、空间分块和线性映射|3,600 个 1280 维 token',NAVY,True)])
    p.tag(54,483,'B    下列三个残差子层重复 20 次    /    调制参数由时间特征提供',VIOLET)
    row = p.chain(515,166,[
        ('FINAL LAYER','输出还原','末层调制，输出每块 64 维|反分块恢复 16 通道|x₀ = 0.8z − 0.2 × 输出',BLUE),
        ('03    MLP','前馈变换','归一化与尺度平移调制|1280 → 5120 → 1280，GELU|门控后与输入残差相加',VIOLET),
        ('02    CROSS ATTENTION','条件注意力','图像查询，零文本作条件|条件维 1024，长度 512|门控残差保留原特征',VIOLET),
        ('01    SELF ATTENTION','自注意力','20 头，每头 64 维|Q、K 归一化与旋转位置编码|SDPA 再接门控残差',VIOLET)],connect=False)
    p.flow(d.b,row[3].t,col=VIOLET)
    for l,r in zip(row[:3],row[1:]):p.flow(r.l,l.r,col=VIOLET)
    p.flow(row[1].b,row[3].b,(row[1].b[0],723),(row[3].b[0],723),col=VIOLET,dash=True)
    p.label(1100,753,'下一层，直至 20 层结束',VIOLET)
    last = p.chain(799,148,[
        ('REVERSE NORMALIZATION','反标准化','用均值和标准差还原 x₀|post_quant_conv 16 → 16',ROSE),
        ('DECODER MID','潜变量投影','卷积 16 → 512|残差块、注意力、残差块',ROSE),
        ('UP 2 → UP 1 → UP 0','上采样解码','三级宽度 512、512、256|每级三个残差块，一级放大',ROSE),
        ('UNPATCHER','小波逆变换','末端卷积 256 → 48|逆分块恢复 RGB 三通道',ROSE)])
    p.flow(row[0].b,last[0].t,col=ROSE)


def real_time():
    p = Page('REFERENCE    /    CAUSALITY','真实时间轴上的几何、观测和评估',
        '输入组 i 的时间只由实际传感器记录确定。图示 j 为留出观测，间隔按同一段的记录索引选择。时间轴只表达先后关系。',
        'outdoor24.py#prepare road24.py#prepare street_fit.py#visible_since real24_eval.py#evaluate',
        '因果约束按消费时刻判断    当前留出的扫描等到未来输入时刻满足采样边界后才可使用。历史帧已经生成的 SR 和预测结果不会被后来的信息改写。')
    for x,name in [(261,'过去已完结的观测'),(685,'当组图像 i'),(1115,'本帧预测已锁定'),(1541,'之后的观测 j')]:
        p.label(x,248,name,NAVY)
    p.flow((64,281),(1737,281),col=NAVY)
    for x in [261,685,1115,1541]:
        p.rect(x-7,274,14,14,NAVY,r=7)
    p.chain(330,172,[
        ('PREVIOUS SCAN','上一组点云','检查可用时间和摘要|相邻不同扫描估计平面运动|重复扫描不增加支持数',BLUE),
        ('IMAGE GROUP','当前鱼眼和场景记录','核对标定与实际曝光时刻|使用已生效车位和静态调查|只在有依据时保留标线',BLUE),
        ('MODEL    /    NO TARGET','按封存输入生成','历史状态只来自前一时刻|当帧与以后扫描不传给模型|输出 RGB 后锁定摘要',VIOLET),
        ('POST ONLY','留出观测核验','以独立光流检验近地共视点|检查提前遮挡和高度偏差|结果不能回流到当前输入',AMBER)])
    p.table(54,564,[288,570,428,406],[
        ('环节','允许读取','排除或拒用','可追溯输出'),
        ('因果位姿','已完成扫描，前、后、左路近地纹理运动。','未完扫描、未来位姿、重复扫描增量。','平面位姿、重置、真实时间差。'),
        ('路侧与停车 SR','世界系表面、过往支持、当时已核查的锚点。','后验轨迹、标签 OCC、未激活物体。','道路、静态物体、周车姿态和 ID。'),
        ('冻结推理','四路像素、有效域、当前几何与历史特征。','目标 RGB、真实标签、未来扫描。','原始连续 RGB、输入和权重摘要。'),
        ('实景核验','封存预测、独立观测和可核实地面共视点。','缺乏证据的位置不参与正确率推断。','支持数量、颜色误差、未知范围。')],high=60)
    p.note(54,891,1692,'无点云的 AVM-SLAM 支路只在有限地面上建立近似，右路保留给运动独立检查，仍作为第四路图像传入主模型。','',TEAL,62)


def projection():
    p = Page('REFERENCE    /    PROJECTION','几何上可投影，是否就能看到表面',
        '侧视示意按固定机位绘制，车辆和障碍物为示意轮廓。主相机光轴下俯 21°，水平视场 110°，由宽高比换算垂直视场约 77.6°。',
        'temporal.py#target_rays temporal.py#Surround.project_depth street_support.py#opportunities geometry.py#Renderer.draw',
        '四个条件不能互换    已画出几何、镜头能采到、网络实际利用和输出结构正确需分别检查。无遮挡的车顶真值无法由侧镜头观测直接推出。')
    p.rect(54,226,1070,488,WHITE,LINE,8)
    # X axis 39 units/m. The camera at x=-8,z=6 and ego origin at x=z=0.
    ox,oy,s = 470,642,39
    cam = ox-8*s,oy-6*s
    p.line([(86,oy),(1096,oy)],SUB,3)
    p.line([(ox,300),(ox,oy-64)],LINE,2,False,True)
    p.line([cam,(cam[0],oy)],BLUE,2,False,True)
    p.line([cam,(ox,cam[1])],BLUE,2,False,True)
    p.line([cam,(760,cam[1]+602*math.tan(math.radians(21)))],BLUE,2,True,True)
    p.txt(199,394,'21°',18,BLUE,True)
    p.txt(111,536,'6 m',20,BLUE,True)
    p.line([(cam[0],665),(ox,665)],BLUE,2)
    p.label(314,688,'后方 8 m',BLUE)
    p.rect(cam[0]-14,cam[1]-10,28,20,NAVY,r=4)
    p.txt(88,278,'目标跟车机位',24,INK,True)
    p.txt(88,315,'(−8, 0, 6) m',20,BLUE)
    p.line([(154,340),(154,388)],SUB,1.6)
    for x,w,h,lab,col in [(ox,186,64,'自车',NAVY),(776,156,76,'遮挡物',SUB),(988,151,58,'远处表面',TEAL)]:
        p.rect(x-w/2,oy-h,w,h,col,r=6)
        p.txt(x,oy-h/2+(20 if col==SUB else 0),lab,19,WHITE,True,anchor='middle')
    lens = ox+2.48*s,oy-.85*s
    point = 988,oy-58
    p.rect(lens[0]-6,lens[1]-6,12,12,TEAL,r=6)
    p.txt(573,540,'前鱼眼',19,TEAL,True)
    p.line([(597,555),lens],TEAL,2)
    p.line([cam,point],TEAL,2.6,True)
    p.line([lens,point],ROSE,3,False,True)
    p.rect(point[0]-6,point[1]-6,12,12,TEAL,r=6)
    p.txt(715,340,'目标相机可以看见表面点 P',21,TEAL,True)
    p.line([(917,369),(988,551)],TEAL,1.5)
    p.txt(696,685,'鱼眼到 P 的光路被截断',20,ROSE,True)
    p.note(1167,226,579,'01    目标可见','目标机位深度测试选择白模前表面。|相机和四路鱼眼的视点并不重合。',BLUE,139)
    p.note(1167,390,579,'02    候选可采样','投影朝前且位于镜头有效域，才可回采特征。|有效坐标仍可能落在另一个更近的物体上。',TEAL,139)
    p.note(1167,554,579,'03    模型实际使用','粗层可向空候选分配权重，细层受实例约束。|即使被取样，也无法保证解码保住轮廓。',VIOLET,160)
    p.chain(778,161,[
        ('GEOMETRY','白模与真值比对','核对轮廓覆盖、位置与遮挡|定位几何端误差',BLUE),
        ('SUPPORT','独立可见性检查','表面朝向和四邻域有效|覆盖率仍是可能可见的上界',TEAL),
        ('DEPENDENCE','关闭一路或历史','在相同输入下做单项干预|看输出是否随证据改变',VIOLET),
        ('RESULT','连续原图验收','看车身、轮胎、接地与时序|逼真程度不能替代空间正确',AMBER)])


def equivalence():
    p = Page('REFERENCE    /    INPUT PARITY','仿真和实景共用接口，各自究竟能提供什么',
        '按当前渲染器和 ParkOcc 露天 road08 分支逐项核对。表中列出代码能表示的内容。功能存在不保证每一帧都观测到某类物体。',
        'scenery.py#compile_map scenery.py#shape street_scene.py#fit street_lens.py#prepare street_replay.py#render',
        '诊断顺序    先查镜头重映射与时刻，再查白模支持和空洞，再查第 08–10 页的取样、细节和历史，最后判读原始画面。')
    p.table(54,225,[211,443,598,440],[
        ('信号或类别','CARLA 训练输入','实景冻结输入','约束和缺口'),
        ('四路 RGB','各独立光心的五面重采样，等距鱼眼。','OCam 转水平等距鱼眼。圆盘与车身遮挡共同限域。','布局一致。有效视野、曝光与光心不同。'),
        ('机位与姿态','世界变换、安装矩阵、仿真帧号。','固定合成机位，已完成扫描和近地观测估计运动。','跨帧误差会影响静态层对齐和历史。'),
        ('1  道路与标线','地图路面三角形及标线信息。','低位点支撑局部地面，额外核验亮带和两侧高差。','无充分依据处不补全整条道路。'),
        ('2  自车与周车','跟踪 ID、姿态、实测尺寸、通用轿车壳。','通用车壳，已核查的停车锚点加因果刚体拟合。','路人和未建模交通参与者只可能见于图像。'),
        ('灯区与开关','自车实测灯态、有效位。周车灯态留给监督。','车壳可给几何灯区。自车开关 3 个零和 3 个无效位。','未知状态不能按熄灭验收。'),
        ('3  建筑','地图包围体和姿态生成体块。','仅在观测支持下生成薄立面。','无法由正面确定背面与内部。'),
        ('4、11  路灯与杆','识别路灯、灯臂、双头杆和普通杆。','复核轴线、高度、半径。杆类按竖杆表示。','没有方向证据时不添加灯臂和灯头。'),
        ('7  植被','树冠与树干或灌木近似。','按可见树干和有回波的冠层生成，保留高度空隙。','图像绿度只作分类线索。SR 不存颜色。'),
        ('5、6、8–10','信号灯、标牌、墙、围栏和护栏。','当前调查层未逐类提供。未确认为墙的遮挡层清空。','未建模不代表物体不存在。'),
        ('历史位移与实例','当前与前一时刻的几何对应。','同一渲染器，依赖估计位姿、实例支持和重置标志。','历史有效位只表示几何检查通过。'),
        ('目标与依据','原始第三人称 RGB 和独立实例真值。','无同机位目标，回放后用留出的独立可见观测。','GT、代理几何、独立观测须分开报告。')],high=60)


def outdoor_geometry():
    p = Page('REFERENCE    /    CAUSAL SR','ParkOcc 的点、面、车和路侧物体如何进入白模',
        '以下为四条并行的数据路径。半米体素用于路面和部分路侧几何，车辆由通用三角网格表示。网络读光栅化结果，不直接读三维体素。',
        'road24.py#Scene street_fit.py#adjust street_scene.py#residual street_paint.py#filter_lines street_unknown.py#withhold',
        '最终汇合    street_replay.render 把地面、标线、路侧和车辆交给 Renderer.draw。未确认的竖向代理先遮挡后清空全部字段，禁止借用被挡表面。')
    lanes = [
        ('A   地形与标线',BLUE,[
            ('FLOOR  /  Z IN METRES','低位回波','世界系 0.5 m 格，|z 在 ±0.22 m 内。|每格至少 2 个回波作直接支撑。'),
            ('EXTRACT','连接自车所在地面','近场凸包与短缺口内插，|剔除不连通区域。平滑高程，|每个有效格生成两个三角形。'),
            ('PAINT','核实路面亮带','最多 6 次过去扫描，横向两侧|高度中位数相差 < 6 cm。|在当前图像核对白色或黄色带。'),
            ('TERRAIN','贴合地表','标线随地面高程升降。|每条带的顶点都须受地面支持。|几何输出保留标线类型和覆盖率。')]),
        ('B   路侧体素',BLUE,[
            ('TRACE','累计穿越和命中','360 × 360 × 38，半米格。|射线从 2 m 起，避开末端 1 m。|重复扫描不增加支持。'),
            ('UPDATE','区分空间证据','去掉已知车体附近回波。|竖向范围 0.33 m < z < 19 m，|记录回波、访问、绿度与高度。'),
            ('VERTICAL','按高度带分离','至少 2 次访问且 3 次命中，|或单格达到 14 次命中。|另查穿越数、邻域和高度。'),
            ('RESIDUAL','保留证实的冠层','合并实测树冠与对象 ID，|树干附近不填整格。|移除与已确认立面或杆重合的块。')]),
        ('C   已核查静态对象',TEAL,[
            ('SURVEY','分时启用人工调查','锁定关键帧、镜头和扫描摘要，|只累积此前已完成的扫描。|轴线或立面须有点云支持。'),
            ('FIT','几何核验','需 ≥ 6 个回波，高度跨度 ≥ 1.3 m，|最高回波 ≥ 2.1 m。|立面另查每米分段的连续性。'),
            ('ACTIVE','核对可见时间','核对轴线投影和镜头，|对象 ID 从 60000 开始。|仅当帧号和时刻均生效才使用。'),
            ('VERTICES','生成三角形','立面、杆体使用通用几何。|树干依观测高度封顶。|树冠来自 B 路有证据的高度带。')]),
        ('D   停放车辆',VIOLET,[
            ('ANCHORS','激活停车锚点','在首次核查时锁定锚点和尺寸。|仅保留可用时刻之后的支持点，|按 0.10 m 格去重。'),
            ('SHELL','对齐车壳','用凸包支撑面与点的有符号间距，|最少 40 点，最多 9 次迭代。|不足时返回原锚点。'),
            ('ADJUST','限制修正幅度','仅拟合平面位置和偏航。|每轴 ±0.32 m，偏航 ±8°，|按 5 帧间隔尝试并衰减修正。'),
            ('ACTORS','核实当前支持','最近已完成扫描需 ≥ 10 点支持。|锚点转换到自车系，带入尺寸、|朝向和跟踪号。未测灯态未知。')])]
    for j,(label,col,steps) in enumerate(lanes):
        x = 54+430*j
        p.tag(x,227,label,col)
        blocks = [p.block(x,257+179*i,402,158,*node,col) for i,node in enumerate(steps)]
        for i,(a,b) in enumerate(zip(blocks,blocks[1:])):
            if j==0 and i==1:
                p.flow(a.l,blocks[3].l,(31,a.l[1]),(31,blocks[3].l[1]),col=col)
            else:
                p.flow(a.b,b.t,col=col)


def conditioning():
    p = Page('OPEN MODEL    /    CONDITIONING','Difix 的文本条件、注意力和可选保护分支',
        'NVIDIA Difix 单图实现。上半部分在神经网络内部。下方保护版只在历史仿真试验中单独合成，原始 M 输出、直接修复版和保护版分别留存。',
        'difix_restore.py#build difix_restore.py#run difix_inputs.py#alpha_for difix_review.py#measures',
        '边界    保护蒙版来自白模，未拿目标语义筛选。白模遗漏或边界偏离时仍可能改动关键物体。保护操作没有时间状态，不能保证视频稳定。')
    p.tag(54,226,'A    CLIPTextModel    /    23 个预归一化 Transformer 层，使用最后一层的全部文本位置',VIOLET)
    a = p.chain(259,162,[
        ('TOKEN + POSITION','嵌入文本','词表 49,408，序列长度 77|词向量与位置向量相加|每个位置宽度 1024',VIOLET),
        ('01    /    SELF ATTENTION','每层的词间注意力','LayerNorm，16 头，每头 64 维|因果遮罩只允许看当前和前文|输出投影后加回输入',VIOLET),
        ('02    /    MLP','每层的前馈网络','LayerNorm，1024 → 4096|GELU，再投影回 1024|残差相加，进入下一层',VIOLET),
        ('LAST HIDDEN STATE','最后归一化','输出 77 × 1024 条件序列|供图像侧跨注意力生成 K 和 V|不使用单个池化向量',NAVY,True)])
    p.tag(54,474,'B    U-Net 的 BasicTransformerBlock    /    与第 21 页各尺度交叉注意力层对应',VIOLET)
    b = p.chain(505,155,[
        ('IMAGE TOKENS','恢复空间布局','输出线性投影，恢复 H × W|与图像块输入残差相加|交还 U-Net',ROSE),
        ('03    /    FEED FORWARD','逐位置变换','LayerNorm 和 GEGLU 前馈层|投影回本层通道宽度|残差相加',VIOLET),
        ('02    /    CROSS ATTENTION','文本条件进入','图像特征生成查询 Q|各位置与文本序列做注意力|再加回图像特征',VIOLET),
        ('01    /    SELF ATTENTION','图像内部建立联系','图像特征归一化并展平|本尺度空间位置之间做注意力|残差相加',VIOLET)],connect=False)
    for l,r in zip(b[:3],b[1:]):
        p.flow(r.l,l.r,col=VIOLET)
    p.flow(a[3].b,(1185,505),(a[3].b[0],451),(1185,451),col=VIOLET)
    p.tag(54,713,'C    仅供独立研究的白模保护    /    直接版整幅保留，另从原始 M 和直接版合成保护版',ROSE)
    p.chain(750,191,[
        ('WHITE MASK','候选纹理区','白模建筑或植被，Z ≥ 12 m|估算高度 ≥ 2 m|不用目标标签划区',BLUE),
        ('EXCLUSION','给关键物体留出余量','距车辆、信号、标牌及灯区 > 20 px|距路面和标线 > 10 px|候选区之外权重为零',BLUE),
        ('ALPHA','按内部距离羽化','额外内缩 3 px，过渡宽度 8 px|线性截断至 [0, 1]|再量化成 8 位混合权重',TEAL),
        ('COMPOSITE','保留三份独立结果','A 为量化权重除以 255|保护版 = (1 − A) M + A × 直接版|四舍五入并检查两端像素',ROSE)])


def blueprint():
    """Cross-referenced full M graph. A reference carries the tensor across lanes."""
    global W,H
    old = W,H
    W,H = 3500,2770
    p = Page.__new__(Page)
    p.items,p.refs,p.controls,p.blocks = [],[],{},[]
    p.id,p.title,p.section = 28,'M 级前向全图与张量依赖','NETWORK    /    MASTER'
    p.size = W,H
    pages.append(p)
    p.rect(0,0,W,H,PAPER)
    p.rect(0,0,W,12,TEAL)
    p.txt(70,64,'REALITYVIEW     /     V1.1     /     FULL GENERATOR     /     REV c096f7f',25,TEAL,True,True)
    p.txt(70,133,'M 级前向全图与张量依赖',56,INK,True)
    p.txt(70,205,'横向箭头连接相邻依赖，跨列与跨行的输入按“来自”后的编号查找。分支并行阅读，编号表示数据依赖，实际调用次序见第 19 页。',26,SUB)
    p.txt(3430,70,'28   /   MASTER',28,NAVY,True,True,anchor='end')
    p.txt(3430,136,'21,060,913   /   93',42,NAVY,True,True,anchor='end')
    p.txt(3430,196,'学习参数总数   /   参数张量数',22,SUB,anchor='end')
    p.line([(70,248),(3430,248)],LINE,2.3)
    lanes = [
        ('A    鱼眼图像与场景描述    /    07、09',TEAL,[
            ('FISH','四路鱼眼 RGB','每帧四个独立光心，前后左右|T × 4 × 3 × 640 × 640，归一化至 [−1, 1]',''),
            ('PIXEL UNSHUFFLE','合并时间和视角','把 2 × 2 子像素移至通道维|4T × 12 × 320 × 320','A1'),
            ('ENCODER.1','保留高分辨率特征','卷积块 12 → 40，空间尺寸不变|4T × 40 × 320 × 320，另送 D1','A2'),
            ('ENCODER.2–3','得到低分辨率特征','步幅 2 的 40 → 48，再做 48 → 48|4T × 48 × 160 × 160','A3'),
            ('SCENE','四路的全局平均','对空间取均值，再对相机取均值|广播为 T × 48 × 90 × 160','A4'),
            ('DIRECTIONS','按方向聚合信息','每路池化至 40 × 40，汇合 6,400 点|根据实际 rig 分配到 8 × 32 个方向箱','A4')]),
        ('B    几何与自车信号    /    02–06',BLUE,[
            ('SCENE RECORD','场景和自车状态','姿态、静态层、车模、标线、自车灯态|当前帧和过往可用信息，不读目标图',''),
            ('RENDERER','白模六路 G-Buffer','z、normal、semantic、instance|backward、attributes，720 × 1280','B1'),
            ('PLANES','组合 24 通道几何输入','13 张属性 + 3 法线 + 6 灯态 + 2 坐标|自车三路开关和有效位只在自车灯区展开','B1 B2'),
            ('STEM.0–1','浅层几何卷积','PixelUnshuffle 2 后变成 96 通道|卷积块 → T × 48 × 360 × 640','B3'),
            ('STEM.2','保留近场特征 near','步幅 2，48 → 96|T × 96 × 180 × 320，跳接到 G2、G3','B4'),
            ('DOWN','生成几何查询 q','步幅 2，96 → 144|T × 144 × 90 × 160','B5')]),
        ('C    纠偏与跨相机匹配    /    07–08',TEAL,[
            ('COARSE Z','按目标像素取深度','Z[4::8, 4::8]，缺失时取 d = 60 m|构造 d、d、0.66d、0.65 min(d, 15)','B2'),
            ('PROJECT_DEPTH','逐假设投向四个光心','经真实相机位置与 yaw 映射|输出 uv 和镜头前方标志','C1'),
            ('QUERY','预测每项的取样修正','q 与 scene 合并 192 → 96 → 48|四路 × 四假设 × (Δx, Δy, 偏置)','A5 B6'),
            ('GRID','偏移、筛选与回采','tanh 限制到每轴 16 个鱼眼像素|按修正坐标双线性采样低分辨率特征','A4 C2 C3'),
            ('MATCH','计算 16 项观测分数','1 × 1 卷积 48 → 24 → 1，加预测偏置|屏蔽无效位置，合并相机与候选维','C3 C4'),
            ('SOFTMAX','加入一个空候选','补分数 0，沿 17 项归一化|保留前 16 项权重 w，权重和可小于 1','C5')]),
        ('D    细节回采支路    /    09',TEAL,[
            ('REDUCE','压缩高分辨率特征','1 × 1 卷积，40 → 18|T × 4 × 18 × 320 × 320','A3'),
            ('FINE Z','生成细网格候选','Z[2::4, 2::4]，重建四组深度|用 fine_rays 得 180 × 320 投影','B2'),
            ('PICK','每台相机选一个假设','对四个权重取 argmax 和对应偏移|每轴复制两次，再取得细层修正坐标','C4 C6 D2'),
            ('VALID','核查同一实例和正深度','粗细实例相符、d > 0、点在镜头前方|修正坐标在盘内，实景另查有效域','B2 D2 D3'),
            ('MASS','计算每路贡献权重','每台相机四个权重求和，升采样 2 倍|乘有效标志，不重新归一化','C6 D4'),
            ('DETAIL','按视角整合细节','各路回采高分辨率特征，乘权重再求和|T × 18 × 180 × 320','D1 D3 D5')]),
        ('E    观测融合与历史对齐    /    08–10',VIOLET,[
            ('FUSED','粗层外观加权和','沿相机与假设两轴加权求和|输出 T × 48 × 90 × 160','C4 C6'),
            ('ENVIRONMENT','补方向环境','加分箱有效图、方位环绕补边|按目标方向回采，49 → 48，加到 scene','A5 A6'),
            ('COARSE','组成 97 通道观测','48 外观 + 48 环境场景 + 1 权重和|T × 97 × 90 × 160','C6 E1 E2'),
            ('FUSE','得到本帧特征 x','拼接 144 维 q，卷积块 241 → 144|T × 144 × 90 × 160','B6 E3'),
            ('WARP_HISTORY','对齐上一帧特征 p','回采时使用 history_xy 和归一化位移|无效位置清零，零位移直接取原值','B2 H6'),
            ('GATES','重置门 r 与保留门 u','3 × 3 卷积，288 → 288，sigmoid|按通道切分为两组 144 维门','E4 E5')]),
        ('F    时间递推与空间编码    /    10–11',VIOLET,[
            ('UPDATE','候选状态 v','拼接 x 与 r × p，卷积 288 → 144|再用 tanh 限定候选范围','E4 E5 E6'),
            ('HIDDEN','门控更新历史','h = u × p + (1 − u) × v|逐时刻执行，保存本帧 h 给下一时刻','E5 E6 F1'),
            ('SKIP','拼接时序特征','x 与每帧的 h 在通道维连接|T × 288 × 90 × 160，另送 G1','E4 F2'),
            ('MIDDLE','中尺度残差编码','卷积块 288 → 288，步幅 2，再过残差块|T × 288 × 45 × 80','F3'),
            ('DEEP','深尺度空间编码','288 → 576，步幅 2，再过两个残差块|T × 576 × 23 × 40','F4'),
            ('UP16','恢复中尺度布局','插值至 45 × 80，拼接 middle|卷积块 864 → 288','F4 F5')]),
        ('G    跳接解码与细节注入    /    09、11–12',VIOLET,[
            ('UP8','融合时序跳接','插值至 90 × 160，再拼接 skip|卷积块 576 → 144，得到 d','F3 F6'),
            ('GATE','逐点细节门 g','拼接 near、放大的 d 与 detail|1 × 1 卷积 258 → 1，sigmoid','B5 D6 G1'),
            ('INJECT','残差注入 near','1 × 1 无偏置卷积，18 → 96|near + inject(g × detail)','B5 D6 G2'),
            ('UP4','形成两个头共享的特征','拼接放大的 d，240 → 96，再过残差块|T × 96 × 180 × 320，另送 H3','G1 G3'),
            ('RGB.UP','第一次子像素重排','3 × 3 卷积 96 → 144，PixelShuffle 2|SiLU，T × 36 × 360 × 640','G4'),
            ('RGB.BODY','补充局部细节','36 路逐通道 3 × 3，SiLU，1 × 1 混合|与输入特征相加，维度不变','G5')]),
        ('H    五项前向输出与跨帧接口    /    12–13、17',NAVY,[
            ('RGB.OUT','像素级重建','3 × 3 卷积 36 → 48，PixelShuffle 2|12 路逐通道卷积，SiLU，1 × 1 → 3','G6'),
            ('RETURN 1    /    RGB','显示用原始图像','FP32 sigmoid，T × 3 × 720 × 1280|保存原图，修复器只可另读已封存图像','H1'),
            ('RETURN 2    /    AUX','辅助监督分数','1 × 1 卷积 96 → 144，PixelShuffle 4|T × 9 × 720 × 1280，只给监督和评估','G4'),
            ('RETURN 4    /    GRID','全分辨率回采网格','xy + m / (640, 360)，最后一维放坐标|T × 720 × 1280 × 2','B2'),
            ('RETURN 5    /    VALID','历史有效性','由 flags 第 1 位提取，过滤无效回采|T × 720 × 1280','B2'),
            ('RETURN 3    /    HISTORY','跨帧状态接口','1 × 144 × 90 × 160，下一时刻送 E5|新片、断流、重置时不继承旧状态','F2')])]
    seen = set()
    for j,(label,col,row) in enumerate(lanes):
        y = 327+j*292
        p.tag(70,y-41,label,col)
        for i,(code,title,desc,src) in enumerate(row):
            name = chr(65+j)+str(i+1)
            assert all(k in seen or (k=='H6' and name=='E5') for k in src.split())
            seen.add(name)
            x = 70+570*i
            start = len(p.items)
            block = p.block(x,y,510,206,name+'    /    '+code,title,desc,col,solid=name in ('E4','F2','G4','H2'))
            solid = name in ('E4','F2','G4','H2')
            p.line([(x+20,y+155),(x+489,y+155)],'#639698' if solid else LINE,1.3)
            labeltext = '来自   '+'  ·  '.join(src.split()) if src else '源输入'
            if name=='E5':labeltext='来自   B2  ·  H6（仅上一时刻）'
            p.txt(x+20,y+180,labeltext,18,'#c4f4ef' if solid else col,True)
            p.controls[start] = (name,src,len(p.items))
            if i and (chr(65+j)+str(i)) in src.split():
                p.flow(prev.r,block.l,col=col)
            prev = block
    p.rect(70,2606,3360,105,TINT[NAVY],r=6)
    p.txt(92,2639,'阅读约定    T 表示同段连续帧。卷积块 = 无偏置 3 × 3 卷积 + 8 组 GroupNorm + SiLU。残差块 = 输入 + 两个卷积块的输出。未注明的上采样为双线性插值。',23,NAVY,True)
    p.txt(92,2680,'代码定位    white/fit_data.py · white/temporal.py · white/generator.py    /    输入和权重按 best15.pt 核查，未将单帧生成修复器接入主网络。',22,SUB)
    for path in ['fit_data.py#to_device','temporal.py#Temporal.forward','generator.py#Generator.observe','generator.py#Generator.refine']:
        p.refs.append((*source(path),path))
    W,H = old


def arrow(pts):
    x,y = pts[-1]
    u,v = pts[-2]
    a = math.atan2(y-v,x-u)
    return [(x,y)]+[(x-13*math.cos(a+s),y-13*math.sin(a+s)) for s in (-.41,.41)]


def pdf(path):
    scale = .75
    surface = cairo.PDFSurface(str(path),W*scale,H*scale)
    surface.set_metadata(cairo.PDF_METADATA_TITLE,'RealityView V1.1 · 架构与数据流')
    surface.set_metadata(cairo.PDF_METADATA_CREATOR,'RealityView · architecture_atlas.py')
    ctx = cairo.Context(surface)
    def color(col):
        ctx.set_source_rgb(*[int(col[i:i+2],16)/255 for i in (1,3,5)])
    def path_to(pts):
        ctx.move_to(*pts[0])
        for point in pts[1:]:
            ctx.line_to(*point)
    for page in pages:
        w0,h0 = getattr(page,"size",(W,H))
        surface.set_size(w0*scale,h0*scale)
        surface.add_outline(cairo.PDF_OUTLINE_ROOT,f'{page.id:02}  '+page.title,f'page={page.id}',0)
        ctx.save()
        ctx.scale(scale,scale)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for kind,data in page.items:
            if kind=='r':
                x,y,w,h,fill,stroke,r,lw = data
                if r:
                    for a,(u,v) in enumerate([(x+w-r,y+r),(x+w-r,y+h-r),(x+r,y+h-r),(x+r,y+r)]):
                        ctx.arc(u,v,r,(a-1)*math.pi/2,a*math.pi/2)
                    ctx.close_path()
                else:
                    ctx.rectangle(x,y,w,h)
                color(fill)
                if stroke!='none':
                    ctx.fill_preserve()
                    color(stroke)
                    ctx.set_line_width(lw)
                    ctx.stroke()
                else:
                    ctx.fill()
            if kind=='t':
                x,y,s,size,col,bold,mono,w = data
                run = layout(ctx,s,size,bold,mono)
                ink,_ = run.get_extents()
                mid = (ink.y+ink.height/2)/Pango.SCALE
                color(col)
                ctx.move_to(x,y-mid)
                PangoCairo.show_layout(ctx,run)
                ctx.new_path()
            if kind=='l':
                pts,col,lw,arr,dash = data
                color(col)
                ctx.set_line_width(lw)
                ctx.set_dash([8,7] if dash else [])
                path_to(pts)
                ctx.stroke()
                ctx.set_dash([])
                if arr:
                    path_to(arrow(pts))
                    ctx.close_path()
                    ctx.fill()
        ctx.restore()
        ctx.show_page()
    surface.finish()


def svg(page):
    w0,h0 = getattr(page,"size",(W,H))
    title = html.escape(page.title)
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w0} {h0}" '
              f'width="{w0}" height="{h0}" role="img" aria-label="{title}"><title>{title}</title>']
    def vertices(points):
        return ' '.join(f'{u:g},{v:g}' for u,v in points)
    ends = {end for _,_,end in page.controls.values()} if page.controls else set()
    for index,(kind,data) in enumerate(page.items):
        if index in ends:
            pieces.append('</g>')
        if index in page.controls:
            key,src,_ = page.controls[index]
            page_map = {'A':[7,7,7,7,8,9], 'B':[2,3,6,6,6,6], 'C':[8,7,8,8,8,8],
                        'D':[9]*6, 'E':[8,9,8,10,10,10], 'F':[10,10,11,11,11,11],
                        'G':[11,9,9,11,12,12], 'H':[12,12,12,10,10,10]}
            detail_page = page_map[key[0]][int(key[1])-1]
            pieces.append(f'<g data-key="{key}" data-from="{src}" data-page="{detail_page:02}">')
        if kind=='r':
            x,y,w,h,fill,stroke,r,lw = data
            pieces.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" '
                          f'fill="{fill}" stroke="{stroke}" stroke-width="{lw}"/>')
        if kind=='t':
            x,y,s,size,col,bold,mono,w = data
            font = (MONO+', monospace') if mono else (FONT+', Microsoft YaHei, PingFang SC, sans-serif')
            pieces.append(f'<text x="{x:g}" y="{y+size*.355:g}" font-family="{font}" font-size="{size}" '
                          f'font-weight="{700 if bold else 400}" fill="{col}" textLength="{max(w,1):g}" '
                          f'lengthAdjust="spacingAndGlyphs">{html.escape(s)}</text>')
        if kind=='l':
            pts,col,lw,arr,dash = data
            style = 'stroke-dasharray="8 7"' if dash else ''
            pieces.append(f'<polyline points="{vertices(pts)}" fill="none" stroke="{col}" '
                          f'stroke-width="{lw}" stroke-linejoin="round" stroke-linecap="round" {style}/>')
            if arr:
                pieces.append(f'<polygon points="{vertices(arrow(pts))}" fill="{col}"/>')
    return ''.join(pieces)+'</svg>'


def drawio(dest):
    doc = ET.Element('mxfile',host='app.diagrams.net',compressed='false')
    for p in pages:
        diagram = ET.SubElement(doc,'diagram',name=f'{p.id:02} '+p.title,id=f'rv{p.id:02}')
        w0,h0 = getattr(p,'size',(W,H))
        model = ET.SubElement(diagram,'mxGraphModel',pageWidth=str(w0),pageHeight=str(h0),
                              grid='0',guides='1',page='1',background=PAPER)
        root = ET.SubElement(model,'root')
        ET.SubElement(root,'mxCell',id='0')
        ET.SubElement(root,'mxCell',id='1',parent='0')
        def cell(name,parent,style,box,text=''):
            v = ET.SubElement(root,'mxCell',id=name,style=style,parent=parent,vertex='1',value=text)
            x,y,w,h = box
            ET.SubElement(v,'mxGeometry',x=f'{x:g}',y=f'{y:g}',width=f'{w:g}',height=f'{h:g}',**{'as':'geometry'})
        for j,b in enumerate(p.blocks):
            cell('g'+str(j),'1','group;html=0;',(b.x,b.y,b.w,b.h))
        def terminal(point):
            x,y = point
            for j,b in enumerate(p.blocks):
                u,v = (x-b.x)/b.w,(y-b.y)/b.h
                if 0<=u<=1 and 0<=v<=1 and (u in (0,1) or v in (0,1)):
                    return f'g{j}',u,v
            return None
        for i,(kind,data) in enumerate(p.items[1:],2):
            name = str(i)
            if kind=='l':
                pts,col,lw,arr,dash = data
                style = (f'strokeColor={col};strokeWidth={lw};endArrow={"block" if arr else "none"};'
                         f'endFill=1;dashed={int(dash)};rounded=0;')
                parent,attachments = '1',{}
                if arr:
                    for suffix,side,point in [('exit','source',pts[0]),('entry','target',pts[-1])]:
                        anchor = terminal(point)
                        if anchor:
                            attachments[side],a,b = anchor
                            style += f'{suffix}X={a:g};{suffix}Y={b:g};{suffix}Perimeter=0;'
                else:
                    for j,b in enumerate(p.blocks):
                        if all(b.x<x<b.x+b.w and b.y<y<b.y+b.h for x,y in pts):
                            parent = f'g{j}'
                            pts = [(x-b.x,y-b.y) for x,y in pts]
                            break
                v = ET.SubElement(root,'mxCell',id=name,style=style,parent=parent,edge='1',**attachments)
                geo = ET.SubElement(v,'mxGeometry',relative='1',**{'as':'geometry'})
                for k,(x,y) in [('sourcePoint',pts[0]),('targetPoint',pts[-1])]:
                    ET.SubElement(geo,'mxPoint',x=f'{x:g}',y=f'{y:g}',**{'as':k})
                if len(pts)>2:
                    array = ET.SubElement(geo,'Array',**{'as':'points'})
                    for x,y in pts[1:-1]:
                        ET.SubElement(array,'mxPoint',x=f'{x:g}',y=f'{y:g}')
                continue
            x,y = data[:2]
            group = next((j for j,b in enumerate(p.blocks)
                          if b.x<=x<b.x+b.w and b.y<=y<b.y+b.h),None)
            parent = '1'
            if group is not None:
                parent = 'g'+str(group)
                x,y = x-p.blocks[group].x,y-p.blocks[group].y
            if kind=='r':
                _,_,w,h,fill,stroke,r,lw = data
                style = (f'rounded={int(r>0)};absoluteArcSize=1;arcSize={r*2};fillColor={fill};'
                         f'strokeColor={stroke};strokeWidth={lw};')
                cell(name,parent,style,(x,y,w,h))
            elif kind=='t':
                _,_,s,size,col,bold,mono,w = data
                style = ('text;html=0;whiteSpace=nowrap;overflow=visible;align=left;verticalAlign=middle;'
                         f'fontSize={size};fontStyle={int(bold)};fontFamily={MONO if mono else FONT};'
                         f'fontColor={col};spacing=0;spacingLeft=0;strokeColor=none;fillColor=none;')
                cell(name,parent,style,(x,y-size*.72,w+4,size*1.44),s)
    ET.ElementTree(doc).write(dest,encoding='utf-8',xml_declaration=True)


def reader(dest,trace):
    content = Path(__file__).with_name('architecture_reader.html').read_text()
    parts,links = [],[]
    for p in pages:
        num = f'{p.id:02}'
        refs = []
        for file,start,end,item in p.refs:
            label = str(file)+(f'  ·  L{start}–{end}' if end else '')
            refs.append(f'<a href="../../../{file}#L{start}" target="_blank" rel="noopener">{html.escape(label)}</a>')
        text = ' '.join([str(r[2]) for kind,r in p.items if kind=='t'])
        links.append(f'<a href="#p{num}" data-no="{num}"><b>{num}</b><span>{html.escape(p.title)}</span></a>')
        content_svg = svg(p)
        ET.fromstring(content_svg)
        parts.append(f'<article id="p{num}" data-title="{html.escape(p.title)}" '
                     f'data-index="{html.escape(text)}" hidden><div class="picture">{content_svg}</div>'
                     f'<div class="sources"><strong>代码定位</strong>{"".join(refs)}</div></article>')
    content = content.replace('<!--panels-->','\n'.join(parts)).replace('<!--menu-->','\n'.join(links))
    dest.write_text(content.replace('<!--checkpoint-->',trace['checkpoint']))


def build(trace,out):
    assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in trace['source'].items())
    assert len(trace['single'])==88 and len(trace['window'])==94
    assert sum(math.prod(v) for v in trace['weights'].values())==21060913
    assert trace['outputs']==[[4,3,720,1280],[4,9,720,1280],[1,144,90,160],[4,720,1280,2],[4,720,1280]]
    pages.clear()
    for f in [overview,acquisition,gbuffer,reality,network,planes,fish,attention,detail,history,decoder,
              heads,losses,lifecycle,difix,fixer,checks]:
        f()
    ledger(trace)
    trace_pages(trace)
    for f in [difix_layers,fixer_layers,real_time,projection,equivalence,outdoor_geometry,conditioning]:
        f()
    blueprint()
    assert len(pages)==28
    out.mkdir(exist_ok=True,parents=True)
    pdf(out/'RealityView.pdf')
    (out/'Network.svg').write_text(svg(pages[-1]))
    reader(out/'index.html',trace)
    drawio(out/'RealityView.drawio')
    print(len(pages),'sheets,',sum(len(p.blocks) for p in pages),'blocks')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    build(json.loads(args.trace.read_text()),args.out)
