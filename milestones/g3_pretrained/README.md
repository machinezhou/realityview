# G3：GCD预训练单路LoRA链路

2026-12-16，工程PASS、画质尚未达标。使用已有CARLA数据和GCD Direct权重，60步时间LoRA微调，验证选择step20；完整测试MAE仅降低0.64%，时序误差未改善。

[测试场景四列对照](gcd-single-view-peft-comparison.mp4)：前视输入｜CARLA Follow GT｜GCD零样本｜GCD+LoRA。64帧、10fps、6.4秒；由原生14帧离线窗口直接切换组成，未融合，不代表原生64帧长期一致性。GT仅用于监督和评估。没有重复帧拉长或后期修饰。

CARLA0.9.15资产，©Computer Vision Center (CVC), Universitat Autònoma de Barcelona，CARLA专用资产CC-BY。GCD基于basilevh/gcd commit761569f3d25f9abff448729d85c94ec710f18df2，代码GPLv3、权重CC BY-NC-SA4.0；保留署名和非商业限制，未分发权重。视频hash见../../reports/g3_gcd_pretrained/media_validation.json。

详细审查与限制见[实验报告](../../reports/g3_gcd_pretrained/review.md)。
