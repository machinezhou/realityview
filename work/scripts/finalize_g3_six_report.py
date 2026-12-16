from pathlib import Path
import json,csv
R=Path(__file__).resolve().parents[2];O=R/'reports/g3_six_adapter'
def read(p):return json.loads((R/p).read_text())
t=read('runs/g3_six_expanded/result.json');e=read('runs/g3_six_expanded_eval/result.json');s=read('runs/g3_six_adapter_smoke_eval/result.json');b=read('runs/g3_gcd_offline_zero/result.json')
rows=[]
for scene in ['val0','test0']:
 for label,d in [('Direct',b),('六路冒烟',s),('扩量微调',e)]:
  x=d['metrics'][scene];rows.append(f"| {scene} | {label} | {x['mae']:.6f} | {x['psnr']:.3f} | {x['temporal_delta_mae']:.6f} |")
resources=[]
for name in ['g3_six_increment_capture','g3_six_adapter_smoke','g3_six_adapter_smoke_eval','g3_six_expanded','g3_six_expanded_eval']:
 d=read('runs/'+name+'_monitor/execution.json')
 with (R/'runs'/f'{name}_monitor/resources.csv').open() as f:peak=max(float(x['gpu_used_mib']) for x in csv.DictReader(f) if x['gpu_used_mib'].strip())
 resources.append(f"| {name} | {d['elapsed_s']:.1f} | {peak:.0f} | {d['exit_code']} |")
text='''## 实际结果

工程链路PASS：六路条件接入、非前视权重更新、冻结骨干保护、保存/加载和独立进程完整推理全部通过。扩大微调完成1200步，到达预设步数预算；最佳适配器为1200步，固定噪声验证损失从0.306672降至0.278736。没有触发资源降配，也没有宣称已收敛。

画质验收FAIL（目标尚未达成）。测试像素MAE相比Direct降低26.15%、相比六路冒烟降低15.74%；道路色调和自车轮廓改善。但自车仍比GT偏暗，建筑、路缘与环岛结构仍变形，远处交通参与者忠实度不足；三帧接触图不能证明连续身份保持。时序误差相比冒烟降低6.95%，仍比Direct高1.01%。不能用单项像素指标宣布时序一致性成功。

| 场景 | 模型 | MAE↓ | PSNR↑ | temporal delta MAE↓ |
|---|---|---:|---:|---:|
'''+ '\n'.join(rows)+'''

指标以RGB归一化到0–1计算；temporal delta MAE比较预测相邻帧差与GT相邻帧差，并非光流或身份跟踪指标。包含原生窗口之间直接切换的边界。验证/测试各仅一段64帧，没有统计显著性或真实域泛化结论。固定seed1234、25采样步、384×256、CFG1.0–1.5。

## 输入依赖与六路收益

错误训练场景输入使首14帧MAE恶化：val0从0.107743到0.209026，test0从0.130343到0.232391，支持模型依赖输入内容。用front替代其他五路后，val0变差至0.109781，但test0反而改善至0.123711。额外五路确实改变输出（平均归一化变化分别0.02306和0.03009），但未获得稳定质量收益，不能宣称六路优于单路。

该对照是在同一个六路适配器上替换观测，并非分别充分训练的单/三/六路模型比较；front_repeat也有分布变化。六路融合为简单逐位置线性映射，各摄像头像素没有空间对齐，CLIP融合缺少显式相机交互；这是可能的能力限制，不是已证明的唯一失败原因。不引入几何模块来掩盖这个限制。

本轮完成预先约定的工程验证、受控扩量及微调。下一项合理实验是在相同数据及预算下评估可学习相机标识/跨视图注意力等预训练条件接口，并做受控单/三/六路对照；不自动继续扩量或无限续训。当前有效执行范围与状态仍以设计树和STATUS为准。

## 资源与复现证据

| 阶段 | 有界执行总秒数 | 整卡峰值MiB（含桌面） | 退出码 |
|---|---:|---:|---:|
'''+ '\n'.join(resources)+f'''

训练PyTorch峰值分配{t['peak_allocated_bytes']/1e9:.3f}GB，推理{e['peak_allocated_bytes']/1e9:.3f}GB；整卡峰值与分配量是不同口径。项目磁盘见[disk.json](disk.json)，限制只读[唯一配置](../../work/configs/resource_limits.json)。P0文件hash及原320清单检查PASS，见[integrity.json](integrity.json)。下载/环境未重复安装。

GCD官方源码固定761569f3d25f9abff448729d85c94ec710f18df2，Direct权重SHA256 `{t['weights_sha256']}`，本轮选定适配器SHA256 `{t['adapter_sha256']}`。保留独立g3_train/g3_carla环境。精确配置、清单hash、参数规模、曲线和资源日志分别见[训练结果](g3_six_expanded/result.json)、[评估结果](g3_six_expanded_eval/result.json)、[代码清单](code_manifest.json)、[增量校验](increment_validation.json)及[实验约定](experiment_contract.json)。

六路冒烟执行后仅改进初始候选保存、缓存后RNG重置和元数据总参数计数；扩大微调使用代码清单所列版本。冒烟结果保留当时实测，没有重写。

## 可视产物与许可

[并排原始视频](../../milestones/g3_six_adapter/gcd-six-view-adaptation-test.mp4)作为六路适配训练链路的工程里程碑上传，非画质达标里程碑。64帧、6.4秒，保留原始窗口切换；仅排版和标题，不融合、不修复生成内容。[媒体核对](media_validation.json)确认64帧。完整原始NPZ、适配器和图像数据保留本地，不提交大权重或数据集。

![原始对照接触图](test_comparison.jpg)

![固定噪声验证曲线](validation_curve.png)

GCD代码GPL-3.0、预训练权重CC-BY-NC-SA-4.0；CARLA代码MIT、资源CC-BY，具体资产以其许可证为准。继承既有许可证限制，不主张商用授权。既有单路、CNN与G2.1失败证据保留，未恢复冻结路线。
'''
p=O/'review.md';p.write_text(p.read_text().split('## 实际结果')[0]+text)
(R/'STATUS.md').write_text('''# 当前状态

- 文档重整PASS：树形设计、唯一STATUS和资源配置已生效，历史设计/交接/CNN执行计划已归档；[整理记录](reports/documentation/reorganization.md)。
- 当前专项：[G3六路预训练适配](docs/design/generation_first/g3/README.md)。六路训练、保存/加载和独立推理工程PASS；未恢复自研CNN或G2.1历史约束。
- 现有320组保留；新增960组通过同步/hash/独立场景校验，累计1280组。扩大微调完成1200步，最佳验证点为1200步。所有控制进程已结束，无待运行任务。
- 画质目标尚未通过：测试MAE较Direct降低26.15%，时序误差仍高1.01%；额外五路收益不稳定。结果、资源、失败例和视频见[报告](reports/g3_six_adapter/review.md)。
- 下一步：在现有数据上设计六路融合/相机条件的受控改进及单/三/六路对照，优先解决额外视图收益和结构/时序问题；未启动新一轮训练或继续扩量，不以无限续训替代诊断。
- 阻碍：无资源阻碍，当前限制是质量和稳定多视图收益。资源只读[唯一配置](work/configs/resource_limits.json)。
''')
