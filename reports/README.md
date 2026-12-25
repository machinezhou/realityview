# RealityView 实验报告

[项目首页](../README.md) · [当前进度](../STATUS.md) · [设计总目录](../docs/design/README.md)

|阶段|主要报告|补充实验|
|---|---|---|
|01 数据与白模|[配对及可见性验收](white/phase1_review.md)|[初始配对](white/pair01.md) · [灯态与标线](white/pair05.md) · [静态层](white/static06.md)|
|02 生成诊断|[初次训练](white/fit01.md) · [五项改造](white/gen02.md)|[细节传递](white/detail01.md) · [射线纠偏](white/ray02.md)|
|2.1 训练充分性|[单帧、四帧与整段拟合](white/memorize02.md)|拟合组只用于诊断|
|2.2 千帧|[多场景训练](white/multi01.md)|跨地图验证|
|2.3 万帧|[S 与 M 容量对照](white/m23.md)|[冻结权重细节追踪](white/trace.md) · [细节还原与扩散](white/appearance_review.md) · [S 模型、采集与标定](white/s23.md)|

V1.1 报告集中在 [white/](white/)。其余目录为旧路线证据，保留原路径供历史引用，不作为开发指令。相关设计见[历史归档](../docs/archive/README.md)。
