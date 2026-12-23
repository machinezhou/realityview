# 当前状态

[总体设计](README.md) · [专项设计树](docs/design/README.md) · [第四阶段深度估计专项](docs/design/depth/README.md) · [长期规则](AGENTS.md) · [资源配置](work/configs/resource_limits.json)

## 当前阶段

**第四阶段 · CARLA 深度估计专项。** 4.1 至 4.4 已完成两条开发片的基线核准、影响排序、观测分析和控制变量对照。[4.5 正式方案](docs/design/depth/README.md#45-针对性优化)只采用第一项长短间隔选择和第二项上方局部校正。正式组合为 `mixlocal`，使用[独立入口](work/scripts/follow8/run.sh)。[复核说明](reports/phase4/follow8.md)列出使用方式、证据与限制。第三项原图重测和第四项来源重选已完成[两轮全片对照](reports/phase4/parallax.md)。仅作为实验保留。正式流程与近地约束不变。

## 冻结基线与限制

- **第一阶段 · 观测保留。** 已完成原始观测与来源回查。
- **第二阶段 · 时空对应。** 保持 [纯视觉无生成版](reports/phase2/night.md) 冻结。优先复核 `runs/night01/index.html` 和固定视觉位姿、只替换源距离的 `runs/depthswap/follow_8m.mp4`。Town02 直行、Town01 右转均为开发片，独立泛化验收尚未完成。
- **第三阶段 · 生成补全。** [原生整帧生成](reports/phase3/native.md)、[保真度分析](reports/phase3/fidelity.md)、[源深度对照](reports/phase3/depth_b.md)与[运动掩膜对照](reports/phase3/motion_c.md)已完成。3.1 至 3.3 及 3.4 B、C1、C2 工程 PASS，已知细节、车辆外观和局部时序仍 FAIL。四组同步审片入口为 `runs/phase3_C/index.html`，原始结果和各组对照保留。
- **第四阶段 · 8 米 Follow。** 保留原始 A，后续对照以 `mixlocal` 为起点。开发片空间通过率 51.50%，严格通过率 32.55%。原基线、第三第四项试验及后续判断复核产物独立保留。原始对照入口为 `runs/phase4_1/index.html`，前两项对照为 `runs/phase4_5b/compare.html`。正式输出在 `runs/follow8_approved_{straight,turn}/follow_8m.mp4`。两条路线共 202 帧工程一致性复核 PASS。空间质量 FAIL，独立场景 NOT_RUN。

产品验收尚未通过。第三阶段 D、E 组、生成优化、生成模型微调、实车扩展及六路和 AnyView 扩展均暂缓。保留 GCD Direct 9000 步。实车资料和派生物仅限本地受保护目录。

## 当前判断与下一步

**[Pi3X 输出头微调与全片对照](reports/phase4/pi3ft1.md)已完成。工程 PASS，替换验收 FAIL。** 保留原版 Pi3X 与正式 `mixlocal`。第 4,000 步在独立验证集的平均相对误差最低，换入开发片后空间通过率从 51.50% 降到 50.04%，202 帧中 149 帧退步。五个检查点留在 `runs/pi3ft1/train/`，对照视频在 `runs/pi3ft1/{straight,turn}/score/comparison.mp4`。测试留出未用于选模或评估。

短间隔改善，正式优先使用的长间隔在原始输出就已退步。人行道与建筑占主要投影净损失。上游成像差异、位姿来源及遮挡变化各自的影响尚未分离。后续如继续估深研究，优先核对长间隔与实际输入条件的差异。未启动新一轮实验。第四项历史来源重选暂缓。

**第三项跨视角匹配与重新测距**单独保留。[手写匹配器复核](reports/phase4/parallax.md#独立选择与后续观测复核)发现，第三项单独启用时，源距离相对误差超过 20% 的情况净减 29,644 次，超过 50% 的情况却净增 22,343 次。工程 PASS，质量 FAIL。保留 `runs/phase4_5e/` 和 `runs/phase4_5f/`，复核轮四组对照在后者的 `{straight,turn}/score/comparison.mp4`。

两个 P0 分别涉及中心与邻域混入不同表面、在其他视角认错细节。右转草坡满足纹理和视差条件的 16,117 次落点中，[15,861 次采样跨实例或类别](reports/phase4/recheck45/footprint.csv)。全片非车辆新增严重错误中，[83,143 / 88,383 次两张照片均偏离超过 4 像素](reports/phase4/recheck45/pairs.csv)。二者分母不同，不相加。相似纹理、遮挡等各自的贡献仍未知。

按[第三项验证方案](docs/design/depth/README.md#第三项跨视角匹配与重新测距)先检验对应点，再检验重测距离。Glob3R 仅完成源码与权重清单核查，未安装或下载权重，运行与效果均为 NOT_RUN。匹配实验不混入微调对照。
