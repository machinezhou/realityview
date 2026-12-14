# P0 环境验证（2026-12-14）

所有环境、缓存、数据及编译产物位于项目内；未更改系统或其他项目环境。

- Python：项目内 conda Python 3.12；完整包版本见 `work/configs/requirements-20261214.lock.txt`。
- PyTorch 2.11.0+cu130 / torchvision 0.26.0+cu130；CUDA runtime 13.0；nvcc 13.0.88。
- RTX 5070 Ti，capability 12.0；PyTorch 包含 sm_120。
- CUDA 矩阵乘法与 CPU 参考结果一致，显式同步成功；上游 CUDA 扩展编译成功。
- 初次编译缺少 `nv/target`，安装 cuda-toolkit 的 cccl 组件后解决；运行库 wheel 缺少 linker 名称，项目内创建 `libcudart.so -> libcudart.so.13` 后解决。可复现脚本：`work/scripts/setup_cuda_link.py`。
- 验证日志：`runs/p0_environment_20261214_verified/stdout.log`；失败记录保留在前两次环境检查目录。
- pip check：No broken requirements found（`work/tmp/logs/pip-check-20261214.log`）。
- 上游测试：17 passed、2 skipped，4.28 秒；跳过项需要 Apple MPS 或 Tesla 数据，不属于本次平台/数据范围。AV2 和 CUDA 测试已实际执行。证据：`runs/p0_tests_20261214/`。
- H.264 编码/完整解码通过：`work/tmp/codec-smoke-20261214.mp4`，320×240，10 帧。

## 数据、模型与许可

- 上游 commit：80a0db0812f22ba6ab5bfdb43d74a93427f7ce4b；源码未修改；LICENSE 为 PolyForm Noncommercial 1.0.0。
- AV2 val 唯一 log：d5fa4d54-74ba-369c-a758-636441ad7f07；公开 S3 来源见 `work/tmp/logs/av2-inventory-20261214.log`；排除两路 stereo，2,398 个文件，共 850,140,995 字节，与远端文件大小清单逐项一致；上游 AV2Log 加载成功。数据为 CC BY-NC-SA 4.0，保留非商业研究限制。
- 深度模型：depth-anything/Depth-Anything-V2-Small-hf；固定 revision：5426e4f0f36572d16453bbda7a8389317b1bef99。发布者元数据及下载模型卡均保存；声明 Apache-2.0。
- 模型位于 `data/models/depth-anything-v2-small`；287 个 tensor 可读取。文件 SHA-256 见 `work/configs/depth-model-sha256.json`。
- Light 配置使用本地模型、关闭 repair；本次不下载 Difix，不使用其他数据集。

## 下载恢复

12 月 12 日会话因额度耗尽退出，后台网络下载失败。12 月 14 日恢复后，PyTorch 完整包通过既有 SHA-256 校验；其他包由 pip 校验下载。统一 torch 约束，避免间接依赖重复选择通用版本。安装/下载耗时不计入渲染性能。下载与安装日志位于 `work/tmp/logs/*20261214.log`。
