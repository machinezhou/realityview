# GCD最小推理预检

本文保留准备阶段记录；最终运行与验收结论见[review.md](review.md)。

## 来源与范围

- 上游： https://github.com/basilevh/gcd ，commit `761569f3d25f9abff448729d85c94ec710f18df2`。
- 权重： https://gcd.cs.columbia.edu/checkpoints/pardom_gradual_rgb.ckpt ，官方ParallelDomain RGB gradual模型；固定训练视角转换，camera_control=none，不支持通过本次接口指定任意Orbit。
- 官方样本：上游 `eval/gradio_examples/pd_scn00506.mp4`，50帧、10fps、640×480；取前14帧，中心裁剪至3:2、缩放384×256，25steps、seed1234。
- 真实域候选：已有AV2 d5fa4d54… 的ring_front_center JPEG，仅RGB、隔帧取14帧（原20fps→10fps），不加载LiDAR、pose或boxes。未运行不能写为通过。

## 许可

上游README的Licenses章节明确：GCD代码GPLv3，模型权重CC BY-NC-SA 4.0，ParallelDomain-4D数据CC BY-NC 4.0。本次科研验证保留来源，不把这些资产视作可无条件商用；未重新分发模型或完整数据集。官方样本来自该仓库。AV2沿用项目已有来源记录。

## 环境与适配

P0环境不改，关键文件哈希核对见baseline_integrity.json。原未使用OmniRe隔离环境通过项目内conda rename转作gcd，复用副本CUDA依赖，不删除数据或P0环境。独立补充GCD依赖。

上游补丁 `work/patches/gcd-no-redundant-loss-download.patch` 为LPIPS增加可关闭重复预训练下载的构造参数；运行器仅在随后完整严格加载GCD checkpoint时关闭。OpenCLIP同样不再另行下载权重；必须通过全部key/shape匹配及strict加载，禁止用随机参数悄悄顶替。默认构造行为保留。

采用PyTorch原生SDPA代替xformers、FP16参数与autocast；保持14帧完整时序解码，不预先降为逐帧解码。配置及运行结果应分别记录。未进行任何训练。

## 下载与预算

原文件21,817,535,685字节，其中state_dict的2479项float32存储共9,618,143,804字节。下载器仅按原ZIP记录范围读取模型张量，跳过训练优化器。每个HTTP Range校验状态、长度、Content-Range并以ETag约束源版本；白名单解析元数据，逐项ZIP CRC校验后保存推理state_dict和SHA256。没有修改权重数值。

预计暂存加最终文件约19.24GB，连同当前项目约23.8GB和预留量低于50GB；实时磁盘限制由bounded_run检查。下载进度可续传；未完成前严禁加载或声称模型通过。首次下载/安装中断后本次核查旧进程均不存在，已恢复下载；无模型实验曾启动。

## 已验证

2026-12-15：依赖检查PASS；meta设备结构检查PASS，2479项key及shape完全匹配，没有遗漏/多余/尺寸不符。6.32秒，不含学习权重推理，不能视为G1通过。环境版本见environment.txt，模型结构结果见model_structure.json。

## 复现入口

先将官方仓库检出到上述commit，应用 `work/patches/gcd-no-redundant-loss-download.patch`。source work/scripts/gcd_env.sh 后，下载器 `python work/scripts/fetch_gcd_weights.py` 会续传并生成元数据清单；`python work/scripts/run_gcd.py --inspect` 核对结构。必须等weight_manifest.json的complete及all_storage_crc_verified为true后再推理。

正式官方样本使用 `python work/scripts/bounded_run.py --name gcd_official_14_monitor --seconds 3600 -- python work/scripts/run_gcd.py --name gcd_official_14`。监控目录与产物目录不同，均拒绝覆盖旧实验。AV2在官方检查后单独运行，参数 `--input data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07/sensors/cameras/ring_front_center --stride 2 --name gcd_av2_14`，同样使用独立的3600秒监控目录。

模型语义核对：本次指定的pardom_gradual_rgb训练配置为move_time=13、interpol_sine、camera_control=none，14帧逐步转换到固定的后上方目标（位置[-8,0,8]，朝向[5.60,0,1.55]）。固定的是预设目标与轨迹，不是全片相机偏移恒定。全程固定目标视角对应上游direct模型（move_time=0），本轮不另下载。G1仅验证指定gradual模型的生成链路，不冒充全程固定Follow验收。
