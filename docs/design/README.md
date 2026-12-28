# RealityView V1.1 设计总目录

[总体设计](../../README.md) · [当前状态](../../STATUS.md) · [长期规则](../../AGENTS.md)

最高技术依据为[《纯白模第三人称神经渲染技术评审稿 V1.1》](RealityView-V1.1.pdf)，共 12 页。下表按主题指向现行设计。阶段进展见[当前状态](../../STATUS.md)，实验结论和待审建议见[报告索引](../../reports/README.md)。

|阶段|设计与交付|继续条件|
|---|---|---|
|01 数据与白模|[场景与配对](pairs.md) · [同步与坐标](pairs.md#同步与坐标) · [G-Buffer](pairs.md#白模生成与六个渲染目标)|六个渲染目标、投影方向、身份、时刻、机位、锚点、灯态和输入隔离通过。|
|02 网络与训练|[当前网络架构](network.md#当前网络架构) · [分级训练计划](network.md#分级训练计划) · [万帧容量对照](network.md#万帧容量对照) · [四万帧扩量](network.md#四万帧扩量) · [侧方车辆补训](network.md#侧方车辆补训)|核对实采分布与重复率，小样本可拟合，灯区可判读，训练曲线、显存、单步耗时和存储量可查。|
|03 独立验证|[T01–T06](network.md#独立验证)。使用预留地图和路线，分场景导出对照视频、指标和失败片段。|核实补车收益、多画、重影和灯态对输入的依赖。仅整体画质改善时先定位失败项。|
|04 实车迁移|[数据核验、直接迁移与补充训练](sim2real.md) · [生成式修复的启用条件](sim2real.md#生成式修复的启用条件)|阶段 2.4 并行验包和冻结推理，先比较未经修复的基础画面。正式迁移仍在仿真验收后进行。|

原稿 SHA-256 为 `d65ad58c75da953342bf924a77bb4fe9b3948240ad2585587a3de57cfd46345a`。

## 架构与数据流图册

**[像素短片《一滴蓝，去了哪里？》](architecture/story.html) · [模型外的数据流](architecture/scene.html) · [从左到右的数据全景](architecture/flow.html) · [逐层回放《还能看见车轮吗？》](architecture/layers.html)**

用本地浏览器打开，整个目录可离线使用。短片从右鱼眼的一个像素出发，依次看邻域编码、第三人称几何查询、取样权重、历史记忆和像素重排。可按空格暂停，按方向键快进或后退，点「拆开这一段」跳到对应内部模块。

模型外的数据流用 9 个环节、40 组对照追踪 CARLA 的四路鱼眼、场景记录、白模、网络输入和视频编码。主例沿用 4.4 万帧侧方补训 M 和当时的白模。类别清单与画面只描述该版本，当前覆盖见[9.6 万帧报告](../../reports/white/expand27.md)。在「视频与核验」中，近远分区单独取自 Town05 验证集。

建议从「白模投影」中的车轮与玻璃开始，接着看「冻结 M」的前轮落点、车下白线和去轮对照。右鱼眼看到蓝车右前轮，跟车机位看到左前轮。两边裁剪都对准前轮区域，不能逐像素相减。可复核[仿真输入](../../white/diagnostics/scene_evidence.py)、[类别统计](../../white/diagnostics/scene_classes.py)、[车轮分组](../../white/diagnostics/vehicle_parts.py)、[几何变更](../../white/diagnostics/wheel_geometry.py)、[冻结响应](../../white/diagnostics/wheel_response.py)和[近远配对](../../white/diagnostics/distance_pairs.py)。

离线页面随仓库提供仿真素材。[输入图导出](../../white/diagnostics/scene_views.py)与[对照图导出](../../white/diagnostics/scene_examples.py)从封存记录生成图像和摘要。[实景输入核验](../../white/diagnostics/observed_inputs.py)及可选实景图册仅在[本地隔离目录](../../AGENTS.md#实车数据隐私)处理。缺少本地实景素材时仍可浏览全部仿真对照。

全景里的光点表示流向。悬停看预览，点击展开模块，再选缩略图看内部运算和张量尺寸。沿输入和去向可跨组跟踪。右下方「在车上选一点」可对照五处的取样落点、补训结果、四万帧基线和仿真参考。「独立修复器」使用[历史同帧对照](../../reports/white/fixer01.md)的三份仿真 PNG，内部只列代码路径与尺寸。

逐层回放覆盖 A1 到 H2 共 44 个模块。先选「前轮」，对照 A3 和 A4，再用「细节融合」对照 G3 和 G4。左边可固定任意一层，右边沿编号或实际连线切换。九个模块还能在左侧菜单选择「同一层 · 单格与邻域」。全景与回放共用[图例和读图说明](architecture/readout.js)，可切回原始通道。

只有标明原始输入、精确还原或真实输出的画面能直接核对 RGB。其他画面展示线性估计、几何着色或信号的作用。看不到某个细节，可能是换算方法没有读出来。各层换算、核验范围和局限见[逐层读图实验](../../reports/white/layers.md)和[逐片指标与摘要](architecture/readout/evidence.json)。

[示例数据](architecture/tensors/sample.js)来自 CARLA 开发片 `side4p059`。以补训 M 最佳权重从第 0 帧开始冻结回放，取第 56 帧，按同一窗口的四帧逐像素核对存档。48 个模块沿用第 28 页依赖图。88 个不同的底层模块各取一次代表性输出，另记录函数计算和中间结果，共 130 张标量图。方向、正负值和取样门值按图例显示。单通道图不能表示整个特征，粗格权重不能解释单个 RGB 的全部来源，五个选点不能用来估计泛化能力。

[逐点核验](../../white/diagnostics/pixel_trace.py)和[张量导出](../../white/diagnostics/feature_tour.py)只读取冻结模型，复核时从根目录加载环境并使用有界执行器。将新运行的 tensors 目录与发布版本核对，保留已有运行。短片播放器和[视频导出脚本](../../white/diagnostics/export_story.cjs)共用[动画源码](architecture/story.js)，后者需 Node、独立目录中的 `@napi-rs/canvas 0.1.80`、Noto CJK 和 FFmpeg。

**[离线交互图册](architecture/index.html) · [矢量 PDF](architecture/RealityView.pdf) · [M 前向全图 SVG](architecture/Network.svg) · [可编辑 draw.io 图源](architecture/RealityView.drawio)**

图册对应代码版本 `c096f7f` 的训练与推理实现。用本地浏览器打开 HTML，可搜索模块名和张量尺寸、放大、导出单页 SVG。第 28 页可点击模块追踪直接输入和去向，沿编号切换模块，或跳到对应详图。PDF 附章节书签，页脚给出源文件和行号。draw.io 文件分 28 页，功能块、文字和连线可编辑。

|复盘问题|从哪页看|
|---|---|
|哪些输入进入训练、冻结推理或独立评估|[01–04 系统与数据流](architecture/index.html#p01) · [13–14 损失和权重](architecture/index.html#p13) · [17 验收](architecture/index.html#p17)|
|一个目标像素如何从四个光心取得外观、融合几何、延续历史并解码|[05–12 M 内部](architecture/index.html#p05) · [18–20 参数与逐层尺寸](architecture/index.html#p18) · [28 网络全图](architecture/index.html#p28)|
|侧方车辆和树木的几何来自哪里，哪些信息仍未知|[23–24 时间轴和遮挡](architecture/index.html#p23) · [25–26 仿真与实景输入、路侧几何和停车拟合](architecture/index.html#p25)|
|独立预训练模型怎样读原始结果|[15–16 Difix 与 Fixer](architecture/index.html#p15) · [21–22 跳接、分词器与 DiT](architecture/index.html#p21) · [27 文本条件与保护分支](architecture/index.html#p27)|

[形状记录](architecture/trace.json)由[核查脚本](../../white/diagnostics/architecture_trace.py)经有界执行器读取补训 `best15.pt`，校验摘要、参数名与形状，并用 PyTorch meta 张量走过四帧前向和携带历史的单帧前向。它不包含权重或图像，不测数值精度。开源分支按本地固定版本源码、模型配置与[Difix](../../reports/white/difix01.md)、[Fixer](../../reports/white/fixer01.md)的加载记录绘制，均未接入主线。

在仓库根目录运行下列命令，可用系统 Python 的 Cairo、Pango、PyGObject 和 Noto Sans CJK 字体，从[绘图脚本](../../white/diagnostics/architecture_atlas.py)、[阅读器](../../white/diagnostics/architecture_reader.html)和上述记录重建图册。实现有变动时需重新核查手绘的数据依赖、模型形状和对应源码位置。

```bash
HOME="$PWD/work/tmp/v11" XDG_CACHE_HOME="$PWD/work/tmp/v11/cache" \
  /usr/bin/python3 -B white/diagnostics/architecture_atlas.py docs/design/architecture/trace.json docs/design/architecture
python3 -B -m unittest discover -s white/tests -p test_architecture.py
```

## 本机环境与目录

2026-12-23 核对的开发机为 Ubuntu 24.04.4 LTS、Ryzen 7 9800X3D、系统可见内存约 46 GiB、RTX 5070 Ti（16303 MiB）、驱动 595.112.07。硬件信息用于复现。执行预算以[资源配置](../../work/configs/resource_limits.json)为准，运行前复测可用量。

- 从仓库根目录加载[环境入口](../../white/env.sh)（`source white/env.sh`），[诊断脚本](../../white/diagnostics/)和[回归测试](../../white/tests/)即可导入 `white/` 的主线模块。[采集](../../white/capture.py)复用 `work/scripts/` 的四光心、切面定义和隔离启动器。
- `upstream/carla-0.9.15/` 为模拟器，扩展地图独立存放于 `upstream/carla-0.9.15-extra/`。可复用同步队列、标定核对、FFmpeg 和对照审片工具。旧机位、旧六路数据和旧评分阈值不用于新路线验收。
- `.conda/envs/white11/` 为 Python 3.10.22 虚拟环境，继承 `g3_carla` 的包，当前工具路径还引用 `g3_train/bin`。训练环境 `.conda/envs/white_fit/` 为 Python 3.12 虚拟环境，继承 `g3_train` 的 PyTorch。新增依赖只写入独立环境。冻结的 [P0 环境记录](../../reports/p0/p0_environment.md)仅供复核，不能据此推断新环境已经支持训练。
- 仿真输入放在 `data/`，试跑、日志和视频放在 `runs/`，临时文件和缓存留在项目内，轻量报告放在 `reports/`。实车资料及一切派生产物仅限项目根目录 `private/`，遵循[隐私规则](../../AGENTS.md#实车数据隐私)。
