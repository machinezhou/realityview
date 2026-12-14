# P1 首轮视觉基线与对照（2026-12-14）

结论：三段 10 秒视频均完整运行，固定跟随比环绕的画面变化指标低；当前基线仍有明显几何缺口、稀疏车辆表面和路面拉伸，尚不作为视觉质量验收通过，不进入 P2。

本轮仅使用几何重建与渲染、既有规则填洞/车身模板。未引入生成式补全、Camera-Only、训练、新数据或 save_world。

## 实验条件

- 上游：80a0db0812f22ba6ab5bfdb43d74a93427f7ce4b，工作树未修改。
- 环境、模型版本及许可沿用 [P0 环境记录](../p0/p0_environment.md)。Depth Anything V2 Small revision 5426e4f0f36572d16453bbda7a8389317b1bef99，离线加载本地模型。
- AV2 val log：d5fa4d54-74ba-369c-a758-636441ad7f07；七路 RGB + 标定 + LiDAR + GT ego pose + 3D boxes，Geometry Oracle。
- 配置：work/configs/av2_light_p1_10s.yaml。相对 P0 仅 max_ticks 40→200；repair 关闭，其他参数不变。
- 两次均从 log 起点 start_s=0 回放 tick 0–199；200 帧、20 fps、10 秒；0 dropped。首 tick 五路相机各缺一次因果可用帧，沿用 P0 初始化行为。
- 虚拟相机距离 12m、高度 5.5m、look_ahead 10m、HFOV 75°。tour 按总时长划分：0–3s 跟随摆动、3–6.5s 环绕、6.5–8.5s 转为前视、8.5–10s 前视摆动。follow 固定 azimuth=0，随自车位姿移动。
- 渲染 960×540，拼接画布 1920×1080；H.264 NVENC，无音轨。两段均完整解码通过。

| 结果 | 环绕 tour | 固定跟随 follow |
| --- | --- | --- |
| 含加载的进程耗时 | 50.52 秒 | 50.51 秒 |
| 2秒采样整卡显存峰值 | 10065 MiB | 10283 MiB |
| 光流补偿残差均值，0–255灰度尺度 | 1.79 | 0.99 |
| 上半画面残差>10像素比例 | 3.84% | 0.44% |
| 下半画面残差>10像素比例 | 1.71% | 0.60% |
| 全画面残差>10像素比例（约） | 2.77% | 0.52% |
| 全画面残差>20像素比例 | 0.81% | 0.09% |

显存包含桌面，每2秒采样可能漏瞬时峰值；进程耗时不包括 P0 环境安装/扩展首次编译。项目约13GB，未触及50GB或1小时上限。

## 指标解释与局限

运行固定上游的 scripts/video_check.py（自动调用 flicker_flow.py），对第1–198帧采用前后邻帧光流补偿后的较小灰度差，模糊后统计。使用画布左上1440×810主视图并缩小一半。上/下半只是屏幕位置，不是真实远近分割。HUD、自车、天空和规则填洞均包含在指标中。

“popping”是上游脚本名称；这里的数字是强残差像素占比，不是对象消失概率，也不是坏帧比例。快速视角变化、遮挡露出、光流失效都会产生残差；模糊、均匀填色又可能降低指标。不能以数字低于真实相机参考来声称画质更好。真实相机两块参考残差均值约2.2–2.5，与重建画面视场、纹理密度不同。

## 人工时间序列检查

使用 Video Understanding 查看 tour 每秒概览、follow 的1/3/5/7/9秒，并对 tour 4.2–4.4s、7.6–7.8s 和 follow 2.8–3.1s 以10fps查看短序列。另保存上游连续8帧放大图。未做逐对象全片跟踪评分。

| 时间/片段 | 直接观察 | 判断 |
| --- | --- | --- |
| 0s，两片 | 初始仅自车和默认背景，随后建图 | 启动缺口，不能当作全程完整场景 |
| 1–3s，follow | 街道方向、主要墙面和自车连续可辨；墙边、天空有碎片，路面有延伸纹理 | 主体定位可用，细节和覆盖不足 |
| 2.8–3.1s，follow | 对向银色车连续向左下移动，车身周围存在颗粒/模糊边缘 | 这段未见多车身长拖尾；不能据此证明所有动态对象通过 |
| 4.2–4.4s，tour | 近处树干/树冠由右向左扫过虚拟镜头，短暂遮挡自车，表面为粗大离散斑点 | 4.35s强残差占21.32%；含正常遮挡变化与稀疏近景，不可全部叫闪烁 |
| 7.6–7.8s，tour | 树木再次横越镜头，前景车辆表面破碎，遮挡区域快速改变 | 7.65s强残差占16.77%；同类视角/遮挡敏感问题 |
| 5–9s，follow | 无环绕仍有屋檐/树木缺口、天空横向接缝、车辆表面颗粒与路面拉伸 | 不是只改相机轨迹就能消除的几何/覆盖问题 |

静态主要布局没有明显整体崩塌；但精细表面完整性不足。动态车辆在已检查窗口内能连续移动，但无充分证据给全片“无严重拖尾”盖章。保留当前画质未通过的结论，不借助生成式补全掩盖。

## 原因判断和下一步

已支持的判断：相机大幅绕行经过近处物体会显著增加强残差；固定跟随降低了该指标，但保留几何缺口。关于深度误差、多相机融合、规则填洞和动态记忆各自贡献，目前还只是候选原因，没有隔离实验不能断言根因。

追加高度对照的结果见下：降低相机未解决缺陷，保留5.5m固定跟随基线。下一条明确动作是在相同固定视角短窗口中，仅关闭 ground_fill 检查路面拉伸是否来自规则填洞，并单独记录空洞增加量；不是直接采用关闭结果。当前不扩大到新数据或 P2。

## 精确产物与复现

- tour 视频：runs/20261214_084519_p1_tour_10s/demo.mp4。
- follow 视频：runs/20261214_084743_p1_follow_10s/demo.mp4。
- 原始 metrics、配置、日志、连续8帧局部图、flow_maps.npy：上述各运行目录。
- wrapper 日志/资源：runs/p1_tour_10s_20261214/、runs/p1_follow_10s_20261214/。
- 轻量归档：[tour概览](tour/overview.jpg)、[follow概览](follow/overview.jpg)、[tour统计](tour/popping.json)、[follow统计](follow/popping.json)；同目录包含 execution、metrics、resources、视频解码和上游检查输出。

```bash
source work/scripts/project_env.sh
export HF_HUB_OFFLINE=1
python work/scripts/bounded_run.py --name p1_tour_repeat --seconds 3600 -- python work/scripts/run_p0.py --config work/configs/av2_light_p1_10s.yaml --log_path data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07 --headless --tour --name p1_tour_10s
python work/scripts/bounded_run.py --name p1_follow_repeat --seconds 3600 -- python work/scripts/run_p0.py --config work/configs/av2_light_p1_10s.yaml --log_path data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07 --headless --azimuth 0 --name p1_follow_10s
```

对实际新运行目录执行：`python upstream/open-reality-view/scripts/video_check.py <run> --frames 20 60 100 140 180`，再执行 `python work/scripts/summarize_video_check.py <run> <report-dir>`。

## 追加单变量实验：相机高度 5.5m → 3m

- 使用 `work/scripts/run_view.py --camera-height 3` 覆盖虚拟相机高度，其余仍是相同配置和 `--azimuth 0`。wrapper 日志记录实际高度；上游源码未修改。距离仍12m，look_ahead仍10m，改变高度会自然改变俯视角。
- 运行：runs/20261214_085242_p1_follow_h3/；监控：runs/p1_follow_h3_20261214/；三段均为200 ticks、0 dropped、10秒，完整解码通过。
- 用时50.52s；采样整卡峰值10426MiB。光流残差均值1.05，上半>10为0.61%、下半1.02%，全画面约0.81%；>20为0.18%。
- 查看1/5/9秒后，建筑顶部缺口、天空接缝、周围车辆粗糙表面和路面拉伸仍可见；不能认定该修改改善画质。相对5.5m跟随的0.52%，残差比例上升，但视场内容比例同时改变，不解释为几何误差定量上升。
- 保留5.5m固定跟随作为后续基准；停止继续调相机，转为定位具体图像生成环节。没有启用生成式补全。
- [低相机概览](follow_h3/overview.jpg)、[统计](follow_h3/popping.json)，同目录归档全部轻量证据。

```bash
source work/scripts/project_env.sh
export HF_HUB_OFFLINE=1
python work/scripts/bounded_run.py --name p1_follow_h3_repeat --seconds 3600 -- python work/scripts/run_view.py --camera-height 3 --config work/configs/av2_light_p1_10s.yaml --log_path data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07 --headless --azimuth 0 --name p1_follow_h3
```

本轮完成三项有边界的基线/视角实验，运行功能通过，P1画质验收仍不放行。后续根因定位保留为下一轮，不将这次观察升级为已经证明的缺陷来源。

后续已完成[填洞函数级隔离实验](ground_fill_diagnostic.md)：关闭未改善总体画质，保留原设置；详见专项报告与当前STATUS。
