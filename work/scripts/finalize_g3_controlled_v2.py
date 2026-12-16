"""Write the completed experiment review without promoting a test-selected model."""
from pathlib import Path
import json
R=Path(__file__).resolve().parents[2];O=R/'reports/g3_controlled_v2'
def read(p):return json.loads((R/p).read_text())
D=read('reports/g3_controlled_v2/final_comparison.json');B=read('reports/g3_controlled_v2/comparison.json')
T={a:read('runs/g3_v2_'+a+'/result.json') for a in ['six','single','three','crossview']}
labels={'Baseline':'原基线','six':'六路续训','single':'单路','three':'三路','crossview':'六路+条件注意力'}
rows=[]
for key,label in labels.items():
 v=D['val0'][key];t=D['test0'][key];rows.append(f"| {label} | {v['mae']:.6f} | {v['temporal_delta_mae']:.6f} | {t['mae']:.6f} | {t['temporal_delta_mae']:.6f} |")
selection=[]
for a,t in T.items():selection.append(f"| {labels[a]} | {t['selected_step']} | {t['initial_validation_loss']:.6f} | {t['best_validation_loss']:.6f} |")
text='''# G3固定数据续训、视图数量与条件注意力对照

结论：工程执行PASS，稳定质量提升FAIL，保留上轮六路最佳模型，不自动晋升本轮最终点。四分支均完成相同1800步；没有采集或扩量，没有换生成骨干、调整实时性或轻量化。当前状态见[根STATUS](../../STATUS.md)，本报告只记录证据。

## 实验控制

基线为上轮1200步选定适配器，SHA256 `960c7a67ea67db4c52fe93f94411ef8d5a7cd7df3194476fdf0a553d1eedee6b`。现有1280组固定，1152/64/64训练/验证/测试，地图隔离与清单hash不变。GCD Direct、冻结VAE/CLIP、原生时间机制和time-LoRA保持不变。

四分支从同一适配器出发，Adam1e-4、seed1234、batch1×14帧、相同1800步及场景/窗口顺序；内部每300步验证、CPU/GPU固定seed4321。优化器重新初始化，未假称精确恢复旧动量。无分支早停。单路front、三路front/front_right/front_left、六路全部；缺失编码归零并通过扰动隔离检查。前三分支可训练参数均18,038,880；注意力分支18,062,820，仅多23,940个条件侧参数。数据、步数和随机窗口一致，不声称有效输入信息量或FLOPs相等。

第四分支只增加相机ID/空间位置编码和标准跨视图注意力的零残差条件模块，保持time-LoRA范围不变。固定来源与适配边界见[成熟机制审查](mechanism_audit.md)。它不是完整MagicDrive/MVDream复现，也没有载入其跨视图权重；结论只能约束当前条件侧小模块，不能推广为“跨视图注意力无效”。

单/三路继承共同六路训练历史，比较的是相同已训练初始化后的可用摄像头数量，不能当成从预训练起点独立训练的完整摄像头数量定律。仅一个seed、一个验证场景、一个测试场景，没有统计显著性结论。

## 验证选点与收敛趋势

| 分支 | 本轮选定步数 | 起点验证损失 | 最佳验证损失 |
|---|---:|---:|---:|
'''+ '\n'.join(selection)+'''

六路续训六个验证点均未优于原基线；新注意力分支同样选回第0步。普通六路末点0.283227、注意力末点0.282033，都高于起点0.278736。单路仍缓慢下降，三路在900步后没有刷新最佳。本轮只支持“当前设置下六路验证收益进入平台/波动”，不证明全局收敛；重新初始化Adam及固定学习率也是限制。不能因单次固定噪声损失下降宣称画质提高。

最初的独立推理采用验证选点。因此六路和注意力的最佳点输出与原基线完全相同，这是正确的基线保护，不是已训练注意力没有改变输出的证据。为完整验收，另行推理统一第1800步的最终模型，没有增加训练。单路最佳就是1800步，逐tensor完全相同检查后复用输出；见[等价证据](single_final_equivalence.json)。最佳点和最终点都保留。

![固定噪声验证曲线](validation_curves.png)

## 同为第1800步的原始输出

| 模型 | 验证MAE↓ | 验证帧差误差↓ | 测试MAE↓ | 测试帧差误差↓ |
|---|---:|---:|---:|---:|
'''+ '\n'.join(rows)+'''

原基线是固定参考，未再训练；其余四行均为本轮新增1800步。六路末点测试MAE比原基线低3.82%，帧差误差低0.50%，但验证MAE恶化6.59%、帧差误差恶化12.32%，故不能靠测试集晋升模型。统一末点中六路在这个测试场景略好于单/三路，但验证场景反而单路较好，额外五路收益仍不稳定。

条件注意力末点较普通六路末点在验证/测试均更差，没有支持替换现有融合的证据。相机MLP及注意力参数确实更新，见[参数变化](crossview_parameter_changes.json)。但首14帧相机编码置零/错序的平均输出变化只有约0.00022–0.00027（0–1尺度），相机身份利用很弱；这不同于证明六路内容完全未被使用。

所有末点错误场景输入都会明显恶化首14帧误差。front替代其他路时，六路测试首14帧MAE几乎不变（0.124846对0.124865），注意力甚至从0.129095改善为0.127800。模型依赖输入内容，但额外视图的收益不可靠。反事实替换不是重新训练对照，不能单独决定视图数优劣。

## 四项质量验收

- 场景忠实度：FAIL。测试环岛、建筑立面、路缘、绿化及远处交通细节仍不对应GT；验证场景的建筑形状和路边设施持续失真。像素均值不能替代物体级忠实度。
- 自车外观：PARTIAL，未达标。末点自车蓝色比原基线的偏暗外观有所恢复，但局部颜色/尺度/姿态仍与GT有差异。仅从接触图抽样不能证明全程身份保持。
- 空间结构：FAIL。尤其测试末段环岛入口、道路曲率和建筑边界仍有明显变形，新增条件注意力没有解决。
- 时序一致性：FAIL。验证帧差误差全部高于原基线，测试仅普通六路末点有很小改善。原生14帧窗口直接切换，未融合。额外分开记录窗内与边界误差，见[末点指标](final_comparison.json)；帧差不是光流或身份跟踪指标。

![测试末点对照：GT、固定基线、六路、单路、三路、注意力](test0_final_comparison.jpg)

![验证末点对照](val0_final_comparison.jpg)

## 保留与下一步

保留当前已认可的基线，所有新适配器、末点及原始NPZ另存。空间相关层LoRA本轮NOT_RUN：在已有VideoUNet空间transformer投影上插入PEFT技术上可行，官方代码已有空间transformer_blocks与独立time_stack，未与条件机制一起改。若继续，应单独验证空间适配范围或优化器/学习率续训策略，不能同时改二者，也不依据本轮负结果转向从零模型或新增几何Teacher。

当前候选的弱相机敏感性和结构失真提供了下一步诊断依据，但本轮不能断言唯一瓶颈。没有擅自扩量、追加多轮超参搜索或恢复冻结实验。

## 资源、复现与产物

各训练约17–18分钟，所有阶段正常退出且未触发资源降配；实际资源见[主序列](resources.json)和[末点评估](final_eval_resources.json)。每个分支含本身训练及推理均在单次模型耗时预算内。四分支串行，总工作耗时大于单个分支，不能把全组耗时当成单模型速度。

基线、P0和两份数据清单未变，项目占用与公平窗口序列hash见[完整性](integrity.json)。配置见[实验约定](experiment_contract.json)，训练原版本hash见[原始代码清单](code_manifest.json)，补齐末点评估后的代码见[最终清单](final_code_manifest.json)。原始选点推理脚本另存eval_selected_v1.py；后续只增加末点加载选项，没有改已执行训练。GCD源码仍为761569f3d25f9abff448729d85c94ec710f18df2，权重与隔离环境沿用上轮，没有安装新依赖。

原始视频为64帧、10fps、6.4秒；仅并排和标题，不融合、不修图。视频保存在本地runs/g3_v2_comparison_media，GitHub同步报告、接触图、曲线和轻量日志。因为没有稳定画质进步，本轮不作为新画质成功视频上传；失败证据完整保留。模型及数据不提交Git。

推理只读取输入RGB，Follow仅训练/评估使用；单/三路未用摄像头在条件融合前归零。离线完整窗口可用。许可证沿用GCD代码GPL-3.0、权重CC-BY-NC-SA-4.0和CARLA对应资产许可；外部机制仅审查，无新权重下载。
'''
(O/'review.md').write_text(text)
(R/'STATUS.md').write_text('''# 当前状态

- 当前专项：[G3固定数据续训与受控对照](docs/design/generation_first/g3/README.md)。本轮已完成，无运行中的训练或评估；1280组及场景划分不变。
- 工程PASS：单/三/六路和条件注意力四分支各1800步、相同训练窗口序列；最佳点及统一末点推理完成。没有扩量，没有更换GCD预训练骨干。
- 质量未达标：六路续训和注意力分支均未刷新验证最佳，选回第0步。六路末点测试略改善但验证退化；多视图收益不稳定，条件注意力未带来稳定收益。详见[本轮报告](reports/g3_controlled_v2/review.md)。
- 保留原基线：runs/g3_six_expanded/adapter.pt，hash960c7a67…eedee6b；本轮分支及失败例独立保留。未依靠测试集晋升模型。
- 下一步：基于当前证据，单独设计空间相关层LoRA或续训优化策略的受控验证，不能同时改二者；本轮空间LoRA仅审查可行性、NOT_RUN，不自动继续加步数或扩量。
- 资源无阻碍；P0、基线、数据清单完整性PASS，限制仍见[唯一配置](work/configs/resource_limits.json)。
''')
print('Review and current STATUS updated')
