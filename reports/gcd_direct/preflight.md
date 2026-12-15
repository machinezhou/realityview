# G2固定目标与连续片段预检

用户在G1后认可观感并要求继续，重点解决视频太短。上游同commit的pardom_direct_rgb配置与gradual仅checkpoint路径和move_time不同（0 vs 13），具有相同预设目标位置。direct不反复执行抬升轨迹，适合继续验证固定Follow片段衔接。

参数结构检查2479项全部匹配。新模型9.618GB，其中1058项、3.520GB原存储与已有gradual权重的官方源CRC一致，可复用；剩余约6.099GB分段下载。元数据通过白名单读取，每项新存储CRC校验后保存，完整hash记录于weight_manifest.json。保留两个模型预计43.4GB，下载器另保留1GB预算。新增传输只存内存，RAM不足即停止；中断时内存中的未保存传输需重取，不声称可续传。

许可证沿用GCD代码GPLv3、权重CC BY-NC-SA 4.0；上游https://github.com/basilevh/gcd，checkpoint https://gcd.cs.columbia.edu/checkpoints/pardom_direct_rgb.ckpt 。

先运行14帧AV2同输入短片，再根据可读性运行6窗口/64帧。原始接缝与另存的线性融合版分别审查；不添加几何、CARLA或训练。
