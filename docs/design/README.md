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
