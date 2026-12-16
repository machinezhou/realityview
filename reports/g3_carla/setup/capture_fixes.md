# 采集启动修复记录

1. 首次server启动后旧client没有就绪，新建client探针能读取0.9.15；启动重试改为每轮新建2线程client。此项未改变画质配置。CARLA保持Epic离屏。
2. 发现Unreal内部临时锁路径不遵循TMPDIR；后续server使用现成bwrap，将系统根只读、项目目录可写、/tmp映射项目work/tmp/g3_carla_runtime。GPU设备保持可用；引擎/驱动缓存也指向项目。未更改系统、HOME或P0。
3. 初次采集在预热中发生native destroyed actor错误，0张图像；显式world tick后注册车辆，并在清理前停用autopilot，消除TM悬挂对象。
4. 后续定位相机首帧queue.Empty。sensor_tick设0（每个世界tick采集），订阅后先推进10个预热tick，再进行逐帧严格匹配。正式采样仍每2个0.05秒tick一组，10fps，七路同帧。

失败运行日志及两个空/未完成数据目录保留；没有训练重试或资源降配，没有用错位帧填补。正式数据必须通过validate_g3.py才进入训练。

5. 首个同步完整集在视觉审查中发现关闭postprocess使线性RGB严重截断，判不适于训练；保留于data/carla/g3_smoke_linear_rejected_v1及capture_linear_rejected报告。启用正常RGB后处理、gamma2.2并关闭运动模糊，重新采集同320组。最终同步/哈希/独立地图检查通过，车辆蓝色、道路及天空可辨；没有扩大训练数据。
