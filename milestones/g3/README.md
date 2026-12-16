# G3：六路同步RGB与Follow配对数据链路

2026-12-16。采集工程里程碑PASS：320组、每组6路环视RGB+1路Follow RGB，共2240张，七路同frame ID与时间戳，384×256、10fps。训练3场景Town01，验证Town02，测试Town03。视频为测试场景64帧/6.4秒，六输入缩小排列，右侧为CARLA渲染真值；**没有展示模型生成结果**。

[同步采集示例](g3-six-view-paired-capture.mp4)。CARLA0.9.15，车辆和环境来自内置资产，©Computer Vision Center (CVC), Universitat Autònoma de Barcelona，CARLA专用资产CC-BY；代码MIT，引擎及第三方许可分别保留。本目录仅展示采集视频，不分发引擎/资产包。

简单端到端训练链路已通过，但独立测试泛化和时序质量未通过；不能以真值视频替代模型效果。失败预测保留runs/g3_six_rgb/test0_comparison.mp4。详细证据见[审查](../../reports/g3_carla/review.md)。

视频SHA256：a07302891866b2856f11e0966bf78c7c7fc1b80f6876b7677205de68d3c5a8e8。
