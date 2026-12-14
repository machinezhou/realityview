# P1：规则填洞隔离实验

2026-12-14，结论：关闭填洞会暴露覆盖缺口，未解决近处路面纹理失真、天空接缝或车辆破碎。本轮不采用关闭方案，P1仍为IN_PROGRESS，不进入P2/P5。

## 方法

保持5.5m固定跟随、距离12m、200 ticks及原配置。不能简单设置ground_fill:false：上游把clean_render等前处理也放在该条件内，会引入混杂。新增wrapper只替换ground_fill函数输出；所有输入保持一致，同时计算原插值结果和直接alpha混合背景结果。保存第20/60/100/140/180次调用的配对图，最终视频采用绕过结果。

图在阴影/时序稳定之前截取；成片仍经过原有后处理。自车程序模型、其他车辆模板、天空背景均保留，因此这不是完全无规则补位的重建。函数配对是严格同输入比较；不同运行之间GPU数值及后续时序历史可能有差异，不能把整段视频当作逐像素唯一变量证明。

## 结果与证据

- 200次函数调用、200 ticks、0 dropped；MP4全200帧解码成功，20fps、10秒、1920×1080（核心960×540）。
- 进程退出0，用时50.50秒；每2秒采样整卡峰值10322MiB，包含桌面且可能漏瞬时峰值。项目约13.35GB，未触及50GB或1小时预算。耗时包含配对计算与保存，不是优化性能结论。
- 从第20到199次调用，同输入两图每像素RGB平均绝对差大于10/255的比例平均10.87%。这是填洞的画面影响范围，**不是错误率、道路面积或新几何覆盖率**。
- 第100次调用（约5秒）：差异比例7.91%，alpha<0.5比例27.95%；第180次（约9秒）：分别15.26%、32.83%。alpha低覆盖包含天空等合法背景，不能叫道路空洞率。两种输出共用同一alpha，关闭填洞没有增加几何空洞，只使已有缺口可见。
- [5秒同输入对比](fill_bypass/pair_100.jpg)、[9秒同输入对比](fill_bypass/pair_180.jpg)：由上至下为原插值、绕过填洞、透明度。白色代表缺少覆盖，黑色代表不透明。检查可见远处道路、车旁与墙边由平滑颜色变为背景；近处标线、路面纹理和天空接缝仍保留。不能据此把所有拉伸归因于插值，也尚不能区分剩余失真是深度、融合还是栅格化所致。
- [全片逐秒概览](fill_bypass/overview.jpg)显示缺口持续可见，并非只在启动时出现。
- 上游光流残差均值0.982，>10约0.534%，>20约0.087%；原固定跟随约0.52%/0.09%，没有明显指标收益。该指标不能证明画质通过，也不是动态对象跳变率。

## 复现与来源

沿用[基线报告](p1_baseline.md)的数据、环境与许可：上游80a0db0812f22ba6ab5bfdb43d74a93427f7ce4b（PolyForm Noncommercial 1.0.0）；AV2 log d5fa4d54-74ba-369c-a758-636441ad7f07（©2021 Argo AI LLC，CC BY-NC-SA 4.0）；Depth Anything V2 Small revision 5426e4f0f36572d16453bbda7a8389317b1bef99（Apache-2.0）。无新增数据/模型，无生成式补全；上游源码未修改。唯一新运行补丁是work/scripts/diagnose_ground_fill.py。

```bash
source work/scripts/project_env.sh
export HF_HUB_OFFLINE=1
python work/scripts/bounded_run.py --name p1_fill_bypass_repeat --seconds 3600 -- python work/scripts/diagnose_ground_fill.py --diagnostic-dir runs/p1_fill_pairs_repeat --config work/configs/av2_light_p1_10s.yaml --log_path data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07 --headless --azimuth 0 --name p1_fill_bypass
```

实际视频：runs/20261214_092042_p1_fill_bypass/demo.mp4；监控与日志：runs/p1_fill_bypass_20261214/；全部原始配对图：runs/p1_fill_pairs_20261214/。轻量证据归档到[fill_bypass](fill_bypass/)，包括execution、metrics、resources、decode、光流检查和200次配对统计。诊断视频保留本地，不作为阶段成功里程碑上传。

## 决策与下一条动作

保留原填洞设置，停止对该开关调参。下一轮在P1内选定近处路面失真区域，追溯其观测相机、深度投影及栅格化覆盖，先建立来源证据再决定是否需要几何修改。动态全片拖尾验证仍未完成；不因本轮隔离实验完成而宣告画质验收通过。
