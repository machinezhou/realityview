# 当前状态

- 当前专项：[G3六路适配与扩量](docs/design/generation_first/g3/README.md)。文档树重整完成，引用和职责冲突检查PASS。
- 已有：320组同步六路CARLA配对数据；GCD Direct零样本和单路LoRA链路PASS，单路画质未达标。[证据](reports/g3_gcd_pretrained/review.md)。不重复下载或采集已有数据。
- 当前实验：六路条件适配NOT_RUN；累计1280组增量采集NOT_RUN；充分微调NOT_RUN。单路画质不是前置门槛。
- 下一步：在现有数据上执行六路冒烟，工程通过后新增训练数据并充分微调，完成独立场景及输入对照。
- 阻碍：无。运行前核对进程、产物和[资源配置](work/configs/resource_limits.json)。
