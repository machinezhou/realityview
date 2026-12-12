# 环境与可行性审视

日期：2026-12-12。范围：经用户授权的主机只读检查及上游公开文档/源码审查。未安装依赖、未运行 CUDA 计算、未下载数据、未验证视频流水线。

## 实测环境

| 项目 | 结果 |
| --- | --- |
| OS | Ubuntu 24.04.4 LTS / x86_64 |
| CPU | Ryzen 7 9800X3D，8 核 16 线程 |
| RAM | 46 GiB，总可用约 39 GiB（检查时） |
| Swap | 8 GiB，检查时未使用 |
| 项目所在磁盘 | 约 1.9 TB，剩余约 1.5 TB |
| GPU | RTX 5070 Ti，16303 MiB，总占用约 1405 MiB（检查时） |
| 驱动 | 595.112.07；nvidia-smi 显示 CUDA 13.2 |
| Python | 系统 3.12.3；venv 模块存在；ensurepip/pip/torch/torchvision 未找到 |
| conda | 26.3.2，可执行路径 /home/lawson/miniforge3/condabin/conda |
| 编译器 | GCC 13.3.0；g++、cmake 存在 |
| 当前 PATH 未找到 | uv、nvcc、ninja、ffmpeg、ffprobe |

“未找到”只描述所检查解释器或 PATH，不代表其他隔离环境里不存在。没有导入或修改 SO-101 环境。nvidia-smi 的 CUDA 标注不代表 Toolkit 已安装。

## 检查方法与限制

执行 cat /etc/os-release、lscpu、free -h、df -h /home/lawson/projects/realityview、nvidia-smi；查询各工具路径和版本；用 python3 -B 的 importlib.util.find_spec 检查上述模块。完整终端输出保留在本次会话，本文件是结果摘要，不冒充完整原始日志。P0 执行前须重新采集主机报告，资源余量会变化。

## 结论

P0 Light 值得在当前机器上验证，CPU、内存和磁盘未发现明显阻碍，无证据支持立即升级硬件。16 GB GPU 未被本项目实际验证；不能从 DGX Spark 的统一内存表现推导本机显存足够。当前软件依赖仍需准备。

上游 Light 当前仍配置 max_static=8000000、map_range_m=120、render_w=960、render_h=540。短程通过不证明长程内存稳定。上游 CUDA 代码使用 load_inline 编译扩展，默认缓存可能写到用户目录；必须重定向。RV_NO_CUDA_KERNELS=1 可用于排查 PyTorch 路径，其性能未测。

历史 torch 2.11.0 与查看时上游锁文件的 2.15.0 不同，不应盲用任一锁定。先完成本机兼容性验证，再保存实际依赖锁定。编码模块需先单独验收。P5/P6 保留研究属性，P0 成功不保证最终达到 Bosch 视觉效果。

## 已核对的公开来源

- https://github.com/niconielsen32/open-reality-view
- https://raw.githubusercontent.com/niconielsen32/open-reality-view/main/pyproject.toml
- https://raw.githubusercontent.com/niconielsen32/open-reality-view/main/requirements.lock.txt
- https://raw.githubusercontent.com/niconielsen32/open-reality-view/main/configs/reality_view_av2_light.yaml
- https://raw.githubusercontent.com/niconielsen32/open-reality-view/main/rv/cuda_kernels.py
- https://raw.githubusercontent.com/niconielsen32/open-reality-view/main/rv/runtime/video.py
- https://raw.githubusercontent.com/niconielsen32/open-reality-view/main/scripts/download_av2_log.sh
- https://github.com/OpenRealityView/open-reality-view
- https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html

这些来源为本次网页读取，未固定下载 commit；安装前必须固定上游版本并再次确认。Bosch 页面查看时仍标注论文和模型 coming soon。

## 用户确认

接受 Geometry Oracle 作为阶段成果，要求后续可转向；首轮磁盘预算 50 GB，单次实验上限 1 小时；实验期间无其他 GPU 重负载。具体实施与转向交接要求已写入当前 P0 设计。
