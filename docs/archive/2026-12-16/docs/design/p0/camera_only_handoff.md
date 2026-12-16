> ARCHIVED — 历史证据，禁止作为当前执行指令。现行入口：[总体设计](../../../../../../README.md)。

# Camera-Only 转向准备（源码审计，未执行验证）

基线 commit：80a0db0812f22ba6ab5bfdb43d74a93427f7ce4b。
本文件记录 P0 的后续接口边界；不能据此声称纯图像路径已通过。

| 输入 | 读取位置（上游相对路径） | 当前用途 | 后续替代 |
| --- | --- | --- | --- |
| 七路 RGB | rv/data/av2_log.py: AV2Log.read_image，经 ReplayHarness | 颜色、单目深度、天空与纹理 | 保留 |
| 时间戳 | av2_log.py 文件名索引；harness.py 时钟 | <= 当前 tick 的同步与因果检查 | 保留，统一 ns |
| 标定 | AV2Log._load_calib | K 与 camera→ego 变换 | 固定标定保留 |
| LiDAR | ReplayHarness.latest_lidar；splat/oracle.py | 深度、单目尺度对齐、历史融合 | 视觉深度/多视角几何；尺度需验证 |
| GT boxes | ReplayHarness.recent_annotations；oracle.py:_moving_boxes | 静动态分离、实例坐标与速度、补全模板 | 视觉检测跟踪、实例姿态/速度 |
| GT ego pose | AV2Log.ego_poses；ReplayHarness.ego_pose | 每相机时间的世界变换、tick 自车姿态、虚拟相机和时序重投影 | 因果多相机视觉里程计 |

## 坐标与接口

- AV2 相机命名：ring_front_center、ring_front_left、ring_front_right、ring_side_left、ring_side_right、ring_rear_left、ring_rear_right。
- RGB：HxWx3 uint8；K：3×3；T_ego_cam：4×4，相机到自车；T_world_ego_at_image 和 T_world_ego_at_tick：4×4，自车到世界。
- 相机坐标遵循 OpenCV：x 右、y 下、z 前。空间距离单位米；输入索引为 ns；几何模块部分字段转换为秒，替换时不得混用。
- 当前每路选不晚于 tick 的最近帧，最大时间偏差由 max_skew_ms 控制；图像与几何位姿按各自时间处理。
- AV2Log 构造时就读取 GT pose 与 annotations，因此替换 geometry 配置本身不能证明输入隔离，后续需要隔离 loader/harness。

## 交接要求

保存 config、完整 CLI（含 --tour）、上游 commit、模型 revision、log ID、起始时间和 tick 范围。上游相机轨迹逻辑在 scripts/run_live.py，--tour 的参数不完全在 YAML 中，必须同时保留启动命令。

后续审计须禁止读取 LiDAR/annotations/GT pose 文件，而非只检查模块名；使用人工构造样例验证拒绝读取，再对真实 RGB 子集执行。训练与评估进程可读取监督，但推理进程必须隔离。视觉深度的尺度、ego motion 漂移、动态对象连续性均待 P3/P4 验证。
