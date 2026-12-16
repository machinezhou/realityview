> ARCHIVED — 历史证据，禁止作为当前执行指令。现行入口：[总体设计](../../../../../../README.md)。

# Demo / Teacher / 轻量模型状态

- 设计方向：用户已确认；具体试验细节为本轮建议。
- 总体状态：IN_PROGRESS（A0源码/权重预检）；模型运行NOT_RUN。
- A0：IN_PROGRESS，只读预检完成，最小模型运行NOT_RUN；A1/A2/B0/B1/B2仍NOT_STARTED。
- P2已PASS；当前入口为[候选预检与A0-1计划](../../../../../../reports/demo_teacher/a0/preflight.md)。
- 本轮已做：读取 main 固定版本的 README、P0–P6 设计/状态及关键 P0/P1 报告；核对 OmniRe/DriveStudio、DGGT、Jack-Dong、AZET 公开 README。
- 本轮未做：安装、数据/模型下载、GPU 测试、渲染、训练或视频重新验收。
- 实验产物：无新增。

## 决策记录

2026-12-14：按用户要求改为 Demo 优先；现有因果 Oracle 保留基线，离线 Teacher 可使用未来帧和额外几何，后续轻量推理保持单独输入审计。OmniRe/DGGT 是候选对标，不是已选定实现。原 P3–P6 状态不变，线性前置关系由新路线替代。

## 未解决事项

1. P2 scene_selection.json 未在基线 main 提交；先恢复/重建并核验。
2. OmniRe/DGGT 固定版本、实际权重、数据适配、完整许可和5070 Ti兼容性待核验。
3. 离线优化能否在单次1小时与50GB内达到目标画质未知。
4. Teacher 可见性/置信度与配对数据协议尚未实现。
5. 轻量模型跨视角、泛化、延迟与训练成本均未知。

## 下一条明确动作

执行者先按 [Codex 交接](../../../handoffs/CODEX_HANDOFF.md)核对本地 P2 下载与证据，再完成三场景统一配置基线。仅可提前只读做候选依赖预检；不要并行启动新模型安装或训练。

## 2026-12-14 接续结果（最新）

已完成P2本地恢复审计、对照分类及限定放行。候选固定commit、关键源码和权重元数据见[预检报告](../../../../../../reports/demo_teacher/a0/preflight.md)。DGGT的AV2权重HTTP HEAD可访问、5.41GB，但未下载/加载；AST确认args.difix与-diffusion不一致。OmniRe的旧CUDA依赖、AV2 val转换、sky mask、SMPL和Chase接口待适配。

本次无新增GPU渲染/训练，没有安装新环境或下载模型。原“无新增产物”仍适用于模型实验；新产物为P2审计与A0静态报告。下一步为A0-1最小独立环境预算与AV2小窗口转换，不再恢复P2下载；不需要重新请求已授权的项目内实施许可。
