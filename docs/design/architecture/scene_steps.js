// Comparator pages have two explicit captions. All dimensions refer to the source grid.
(function(root){
'use strict';
const pct=v=>(v*100).toFixed(1)+'%';
const names=['前','后','左','右'];
const count=n=>n.toLocaleString('zh-CN');
function build(d,isSim){
  const blocks=[];
  const final=isSim?'result':'full';
  function group(id,title,thumb,stage,link,source){
    const g={id,title,thumb,stage,link,source,items:[]};blocks.push(g);
    return function(tab,a,b,heading,text,value,desc,focus){
      g.items.push({tab,a,b,heading,text,value,desc,focus});
    };
  }
  const fisheye=k=>['fish'+k,names[k]+'鱼眼 · 输入','640 × 640  RGB'];
  const ref=['reference','第三人称参考','CARLA · 仅评估'];
  const h2=[final,'模型原始输出','H2 · 1280 × 720'];
  const gray=['clay','白模表面','轴深与法线着色'];
  const sem=['class','物体类别','RT2 · 离散类别'];
  const roads=['map','道路和车辆','记录俯视 · 前方朝上'];
  const paint=['paint','标线类型和覆盖率','RT5 · 属性显示'];
  const obs=['grid','四个光心','前、后、左、右'];
  const active=['known','有效表面','白模有深度的位置'];
  const inView=['rig','四个光心与跟车机位','按标定绘制'];
  const car=['vehicles','车辆记录','底面中心 · 长宽 · 朝向'];
  const input=['batch','模型输入','按用途分组展示'];
  const replay=isSim?'side_validation.py':'real24_infer.py';
  let row=group('P1','相机与时刻','grid','影像','A1',isSim?'side/capture_side.py · cameras / record':'park24.py · cameras / OCam');
  row('四路同步',inView,obs,'四个光心拍到的范围不同',isSim?
    '黄色为自车。虚拟跟车机位在后方 8 米、高 6 米。四路记录的曝光时刻一致，采集时还检查了各切面的帧号和位姿。目标机位 RGB 不进入模型。':
    '用每个镜头的原始标定构建光线。四张照片属于同一记录组，组内时间戳不能单独证明四个镜头硬件同步。虚拟跟车机位与仿真一致。',
    isSim?'4 路同刻':'4 路同组',isSim?'仿真帧号 '+d.raw:'上一组到本组间隔 '+d.timing+' 毫秒');
  row('相邻时刻',['prior','前一时刻 · 右鱼眼','第 '+(d.frame-1)+' 帧'],fisheye(3),'先确认时间顺序，再判断画面差别',
    '两张都来自实际输入。每段开头清空历史，其余时刻只用当前与过去的证据。网络跨帧保存特征，前一张照片不会直接拼在本帧旁边。',isSim?'100 ms':d.timing+' ms','两次输入的记录间隔');
  row=group('P2','鱼眼换算','fish3','影像','A1',isSim?'capture.py · lut  /  side/capture_side.py · record':'street_lens.py · prepare');
  for(const k of [3,0,1,2]){
    const a=isSim?['cross'+k,names[k]+'路 · 采样点放回五面','反查示意 · 非完整原片']:['raw'+k,names[k]+'路原始照片','1920 × 1080 · JPEG'];
    row(names[k]+'镜头',a,fisheye(k),isSim?'鱼眼圆盘内的像素从五个切面取色':'用真实镜头标定换成等距鱼眼',
      isSim?'采集用五张 480 × 480 透视图，按射线选切面和整数像素。原切面没有存档。左图用采集查找表把已存鱼眼像素放回切面，暗格没有记录，无法独立核验原切面。':
      '左边是数据集里的原始 JPEG。用 OCam 标定反查原图位置，双线性取色，排除车身和无效区域，调整通道顺序。重新换算后与封存的网络输入逐像素相同。',
      isSim?'5 → 1':pct(d.domain[k]),isSim?'上、下、左、右、前五个切面':'理想圆盘内的有效面积');
  }
  row=group('P3','有效视野',isSim?'faces':'domain3','影像','C2',isSim?'capture.py · lut  /  temporal.py · aggregate':'real24_infer.py · CalibratedSurround');
  for(const k of [3,0,1,2]){
    row(names[k]+'镜头',fisheye(k),isSim?['faces','像素来自哪个切面','方向分区']:['domain'+k,'可用于取样的区域','校准有效域'],
      isSim?'落在鱼眼圆盘内，仍可能被遮挡':'真实镜头覆盖不到整个理想圆盘',
      isSim?'蓝灰为前方切面，左右与上下各有自己的颜色。网络检查前半球和圆盘范围。一个投影坐标落在圆内，仍可能指到更近的物体表面。':
      '青色为可用区，红褐色为圆盘内被排除的像素。偏移后的落点还要求双线性取样覆盖有效区域。有效范围能筛掉镜头外的位置，无法排除物体遮挡。',
      isSim?count(d.faceCounts.reduce((a,b)=>a+b)):pct(1-d.domain[k]),isSim?'圆盘内的目标像素数':'圆盘内不可用的比例');
  }
  row=group('S1','场景记录',isSim?'vehicles':'cloud','场景','B1',isSim?'geometry.py · snapshot / roads':'road24.py · prepare  /  street_fit.py · adjust');
  if(!isSim)row('点云与车辆',['cloud','先前完成的扫描','按高度着色 · 抽样'],roads,'从测距点到停车车辆和道路',
    '两侧采用同一个自车坐标系。左边只显示一轮扫描，每隔一点取一点。右边的停车车位来自历史测量和拟合，地图还会积累过去的观测。点云原值没有直接送给神经网络。',d.age.toFixed(1)+' ms','扫描比当前照片早');
  row('车辆与方位',car,roads,isSim?'蓝车侧面对着跟车机位':'停车车辆由已有观测拟合',
    isSim?'自车为黄色，周车为青色，短横线在车头。蓝车横在道路上，框沿车身朝向绘制。图上的点为附近静态物体中心。':
    '车辆长宽、朝向和位置是估计值。浅线为本帧有支持的标线记录，点为单独测量的静态对象中心。动态和遮挡后的完整结构没有独立真值。',
    String(d.actors.length-1)+' 辆周车','当前场景记录数，含画外车辆');
  row('道路与背景',roads,sem,'记录了哪些表面，哪些仍是未知',
    isSim?'仿真道路用地图边界和宽度展开。建筑、护栏、植被用简化几何。右边是虚拟机位深度测试后最前面的类别，树冠形状和枝叶纹理没有逐一提供。':
    '路面由历史扫描支持或插值得到，部分背景只有粗略形状。未经确认的竖直遮挡仍占据视野，相关缓冲清空为未知。左侧只画登记的位置和线段，右侧还包含地形与粗几何。',
    isSim?count(d.nearMap.length):count(d.counts.coarse),isSim?'自车前后、左右各 20 米内的静态中心':'本帧粗略背景像素数');
  row('类别清单',['registry','类别与形状','未接入项标为灰色'],sem,'分类以后，哪些形状真的放进了场景？',
    isSim?'这版白模给所有车辆使用同一轿车网格，尺寸取自各车的三维框。护栏、围栏和路灯等有独立形状。该版本尚未接入行人。左图数字为这帧实际写入的像素，零也可能表示在画外或被挡住。':
    '周车仅接入有证据的停车目标。树与粗植被共用类别，路灯仅拟合杆体。行人没有独立类别。护栏、围栏等缺少可靠的分类和定位，不能从空缺推断现场不存在。',
    count(d.classes[10])+' 像素','本帧写入的护栏类别 · RT2');
  row=group('S2','白模投影','clay','场景','B2',isSim?'geometry.py · sedan / Renderer.draw':'street_replay.py · render  /  street_unknown.py · withhold');
  row('机位与表面',roads,gray,'换到车后上方，看得见哪些表面',
    '把同一款通用车模按各车尺寸缩放，按位姿摆入场景。从固定机位向前看，重叠处保留近表面。右图是为方便观察加的固定灰色光照，不含车漆和真实轮圈纹理。','110°','水平视场 · 下俯 21°');
  row('覆盖与空缺',gray,active,'有坐标，不等于有准确外观',
    '浅蓝灰为已写入深度的环境，青色为车辆，深色为无有效表面的像素。天空也可能没有深度。这个比例描述输入覆盖，不能当成准确率。',pct(d.geometry/d.pixels),'本帧有效深度占整幅图的比例');
  if(isSim)row('核对轮廓',ref,['outline','周车轮廓重合区','仅评估 · 不进模型'],'整车轮廓相近，轮圈仍可能错位',
    '青色为白模和真值共有的区域，琥珀色为白模多出的部分，粉色为白模未覆盖的真车区域。这个比较只核对外轮廓，门框、轮毂和反光不在统计范围。',pct(d.iou),'这帧周车掩码的交并比','car');
  if(isSim){
    const p=RV_CASES.parts.frames['056'];
    row('车轮与玻璃',['parts','蓝车网格分组','仅诊断 · 部件着色'],gray,'这辆车的两个可见车轮都在白模里',
      '金色是轮组，青色是网格中标为 Glass 的表面。右边是正常几何着色。两次绘制的深度、法线、类别和实例逐像素相同。左边的部件编号不进入网络。轮子与车身在类别图上同属车辆。',
      count(p.Wheel_FL)+' 像素','左前轮 · 左后轮 '+count(p.Wheel_RL)+' 像素','car');
  }
  if(isSim)row('取下轮组',gray,['geometry','对照白模 · 移除周车轮组','重新渲染六组缓冲'],'取下轮组，露出轮拱里面的表面',
    '仅从周车网格中去掉四个轮组的三角面，车体位置、长宽高、自车和鱼眼保持原样。光栅化重新计算深度、法线、遮挡和历史有效性。这个反事实输入只用于检验依赖。',
    count(RV_CASES.wheels.wheel.pixels)+' 像素','本帧轴深发生改变的位置','car');
  row=group('S3','六组缓冲','class','场景','B3','geometry.py · FS  /  fit_data.py · model_input');
  row('0 轴深',gray,['depth','沿光轴的距离','RT0 · 米'],'每个像素存了多远的表面',
    '越近越亮，缺测为深色。取样器沿第三人称射线回到空间，分别按粗细网格投进鱼眼。反投影时用轴深，横向的目标和自车之间的地面距离是另一个量。',
    '1280 × 720','光栅尺寸，后续取样按 8 和 4 像素分格');
  row('1 法线',gray,['normal','表面朝向','RT1 · 三个分量'],'同一辆车的顶面和侧面朝向不同',
    '将法线的三个分量映射为红、绿、蓝。曲面会变色，平面趋于同色。模型只接收前三个通道，不接收这张伪彩图。','3 个分量','相机坐标中的单位法线');
  row('2 类别',gray,sem,'系统已知的是物体类别',
    '灰色为道路，亮白为车，绿色为植被，淡紫为建筑。深色为未知。类别能给出区域和用途，同属一类的对象不一定有相同外观。',
    String(d.classes.slice(1).filter(Boolean).length)+' 类','这帧非空的白模类别');
  row('3 实例',sem,['id','每个物体的编号','RT3 · 编号着色'],'两辆同类车如何分开',
    '颜色只为区分编号。自车为黄。细节分支检查目标白模粗格和细格是否属于同一实例。这个判断看不到鱼眼里是否有另一层表面挡住它。','ID ≠ 可见','编号一致只约束目标白模');
  row('4 运动',['history','历史对应是否有效','青色有效 · 橙色无效'],['flow','回到上一帧的位移','RT4 · 像素'],'只有可靠对应的位置才回采历史',
    '当前格向上一帧查找。右图红色分量随水平位移增大，蓝色分量随竖直位移增大，显示范围为正负 12 像素。无效处不取旧状态。',pct(d.history/d.pixels),'本帧可回采的像素占整幅图的比例');
  row('5 标线',sem,paint,'一条线的位置可以直接写进几何输入',
    '青色为有覆盖率提示的标线，琥珀色为只有类型的提示。标线位置可能来自道路模型，虚线节奏或真实颜色仍需判断。'+(!d.paint?' 此帧没有写入标线提示。':''),count(d.paint),'白模标线类型非零的像素');
  row('5 灯区',gray,['light','车灯几何位置','RT5 · 灯区与有效位'],'灯的位置和是否亮起是两项信息',
    '橙色为几何灯区。自车提供刹车、左转、右转的状态及各自有效位，周车亮灭由网络判断。'+(isSim?'这一帧自车三路灯态均有效且关闭。':'这里自车灯态未知，状态和有效位均为零。'),
    count(d.lamp),'几何灯区像素，含自车');
  row=group('X','模型入口','batch','汇合','B3','fit_data.py · model_input / to_device  /  temporal.py · forward');
  row('输入清单',obs,input,'相机、几何和灯态在这里汇合',
    '每帧四路 RGB 加上六组缓冲和一组自车信号。标定用于构建投影，历史由模型另行传递。图中图块代表各组数值，第三人称照片不在清单内。','8 组','四路鱼眼作为一组，另有标定和历史');
  row('数值转换',fisheye(3),['fish3','归一化后还原','右路 · 逐值核对'],'先把 0～255 转为 −1～1，再核对回原图',
    '输入转为通道在前的浮点张量。这里把送入模型的数值反算回 8 位 RGB，与原像素比较。两边复用已核对相同的像素。核验范围从封存鱼眼开始。','0 像素差',isSim?'本轮核对 5 段共 500 帧':'两段实景 200 帧 · 共 800 张照片');
  row('几何编码',gray,['planes','24 个输入通道','按代码顺序分组'],'展开白模编码器真正收到的数值',
    '原始编号在此转成自车、边界等提示。运动位移另用于历史回采。卡片展示字段和用途，不展示估计车漆。','24 → 96','2 × 2 重排，不丢数值');
  row=group('M','冻结 M',final,'渲染','H2',replay+' · '+(isSim?'compare':'replay'));
  row('原始画面',gray,h2,'白模中的几何能否变成可辨认的物体',
    '左侧只显示几何，网络还看到了四路鱼眼、有效历史和自车信号。右侧是侧方补训 M 的原始输出。没有接入生成式修复。','0 次更新','相同的 best15.pt · 约 2,106 万参数');
  if(isSim){
    const mean=a=>a.reduce((sum,v)=>sum+v,0)/a.length;
    const stripe=d.stripe.slice(1,3).map(a=>Math.abs(
      mean(d.hint.map(i=>a[i]))-mean([...a.slice(0,8),...a.slice(-8)])
    ).toFixed(2));
    const side=d.review.side4p059.side;
    const strength=i=>(100*side.signed[i]/side.contrast).toFixed(2)+'%';
    row('前轮落点',['fishPoint','右鱼眼 · 取样位置','青色细格 · 金色粗格'],['targetPoint','前轮所在的目标区域','金色坐标 · 仅评估'],'右鱼眼看到的前轮在车身另一侧',
      '第三人称可见蓝车左侧。右鱼眼看向车头和右侧。右图的轮圈点在左图对应的主要落点靠近黑色格栅。其他三个镜头的光轴前半球不含这个空间点。网络取的是邻域特征，点色只用来查位置。','447, 361','右路最大粗候选的最近像素','point');
    row('车下白线',h2,['erased','仅清零两项标线提示','保持原鱼眼和轴深'],'拿走标线提示，车下的白线几乎不见了',
      '左右各自从片头递推，只改标线类型和覆盖率。取第 600 行、横坐标 990～1021，比较线内 8 个像素和两端各 8 个路面像素的平均亮度。深度和法线保留。',
      stripe.join(' → '),'这一处白线与路面的亮度差绝对值 · 0～255','car');
    row('细节旁路',h2,['nodetail','移除 G3 的细节注入','保留白模 B5 和主干 G1'],'细节旁路有用，但不能单独补齐车轮',
      '在细节相加前保留旁路的白模特征，其他部分沿用原网络。统计蓝车开发片侧方区间的车辆内部强边，沿参考边缘方向衡量明暗变化。',strength(0)+' → '+strength(2),'侧方车内强边响应 · 非识别率','car');
    const w=RV_CASES.wheels.clips.side4p059.wheel;
    row('去轮对照',h2,['without','移除周车轮组后','冻结 M · 独立历史'],'输入里有车轮，模型能用好吗？',
      '左右从片头独立回放。保留轮组时蓝车下缘有浅色弧线，依旧看不清银色轮圈。全片周车轮区的颜色误差在去轮后增大，另一段侧方片的误差却从 48.17 降到 43.55。不能把白模轮区当成真车轮标注。',
      w.baseline.toFixed(2)+' → '+w.removed.toFixed(2),'本片周车轮区 RGB 平均绝对误差','car');
    row('变化位置',h2,['delta','两次输出的绝对差','亮色表示变化大'],'变化集中在轮拱和车身下缘',
      '右图逐像素平均三个通道的绝对变化，再按红、绿、蓝 5、3、1 倍显示。两次回放的历史也会随几何改变。这里能看出影响传到了哪里，不能凭亮度判断哪一张更准。',
      RV_CASES.wheels.wheel.delta.toFixed(2)+' 级','这帧周车轮区平均 RGB 变化 · 0～255','car');
  }else{
    for(const [tab,key,text] of [['去掉前路','no_front','屏蔽前路鱼眼'],['清空历史','no_history','逐帧清空记忆'],['关闭偏移','fixed','不使用学习的二维偏移']])
      row(tab,h2,[key,text,'独立冻结回放'],'改动一项输入，再看原始输出如何变化',
        '使用相同的权重、图像时刻和机位。变化可以证明模型依赖这项信息。这里没有第三人称实拍，无法据此计算车轮或车窗的还原准确率。','未知','第三人称空间正确性');
  }
  row=group('V','视频与核验',isSim?'video':final,'输出','H2',isSim?'fit_review.py · write_video':'real24_infer.py · movie');
  row('视频解码',h2,[isSim?'video':final,'视频解码后',isSim?'三栏回放中的补训画面':'无损 RGB · 同像素复用'],
    '编码之前，模糊已经存在',isSim?'从原始三栏对照视频解码，取最右侧的补训画面。H.264 的色度采样会改变部分像素。左边的轮圈在编码前就不清楚。':
    '无损 RGB 视频逐帧解码后与原始输出完全相同。为避免重复存图，两侧使用同一份像素。这里检查的是帧内容，实时时间轴另有按实测间隔编码的版本。',
    isSim?d.codec.toFixed(2)+' 级':'0 像素差',isSim?'本帧全图 RGB 平均绝对差 · 0～255':'本段 100 帧全部核对');
  if(isSim)row('仿真参考',ref,h2,'用独立机位核验模型最后画出的图',
    '左边来自同刻专用相机，只作评估。右边来自网络。注意轮圈、前挡风玻璃、车身下缘和远处树木。','1280 × 720','同一时刻 · 同一机位');
  else row('核验范围',active,h2,'能核实的实景范围有限',
    '近地对照只覆盖独立观测能追踪到的位置。距离按地面模型估算。车顶、背面和远处立面缺少第三人称真值，不能从观感推断空间正确。左边是模型几何覆盖，不是独立验证范围。',
    d.support.map(x=>x.toFixed(1)).join('～')+' m','全片近地核验点距自车的估计范围');
  if(isSim){
    const prediction=['prediction','冻结 M 输出','Town05 · 仅验证'];
    const bg=RV_CASES.results.background['100'].aligned;
    row('近远对照',['truth','另一条路线 · 仿真参考','Town05 · 仅评估'],prediction,'换到独立验证路线，看同一类物体的近景和远景',
      '从自车地面中心算水平距离。按同帧、同类分组，比较参考图强边在原位置和原方向上保留的明暗变化。每个距离段至少要有 100 处强边，合计统计建筑和植被。',
      bg.positive+' / '+bg.eligible,'近处响应更高的组数 / 有效组数');
    for(const [key,title] of [['building','建筑'],['vegetation','植被'],['marking','标线']]){
      const r=RV_CASES.results[key]['100'],[near,far]=RV_CASES.example[key];
      row(title+'分区',['area-'+key,title+' · 参考区域','青 0–15 m  /  金 30–60 m'],prediction,title+'的近处明暗变化保留得更多吗？',
        '本帧近处响应 '+pct(near)+'，远处 '+pct(far)+'。彩色表示统计范围，只有参考亮度差超过 20 级的边参与。右下合计来自三段验证片，剔除 '+r.excluded+' 组。连续帧有关联，结果只描述这些样本。',
        r.aligned.positive+' / '+r.aligned.reverse,'近处更高 / 远处更高 · 组数');
    }
  }
  return blocks;
}
root.sceneSteps=build;
})(globalThis);
