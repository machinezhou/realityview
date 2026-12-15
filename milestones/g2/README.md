# G2：固定Follow、6.4秒生成链路

2026-12-15。工程阶段PASS；长期身份一致性FAIL，空间忠实度未验证。左为输入RGB，右为生成结果，每侧384×256。64个不同时间帧，10fps，6.4秒，不是重复或慢放。

- [原始窗口切换版](gcd-av2-follow-6.4s-raw.mp4)
- [重叠融合展示版](gcd-av2-follow-6.4s-blended.mp4)
- [审查与资源证据](../../reports/gcd_direct/review.md)

6个14帧窗口，步长10，重叠4；共享同一全局帧的随机噪声。原始版在1.2、2.2、3.2、4.2、5.2秒切换；融合版对同时间的重叠预测线性混合，会出现重影。不是原生64帧模型，也不代表学会长期一致性。自车从深色变为浅色，建筑、行人与交通细节仍失真。

输入仅AV2前置RGB，无点云、位姿、标注或外部3D车模；自车和未观测区域由模型生成。AV2 Sensor val log d5fa4d54-74ba-369c-a758-636441ad7f07，©2021 Argo AI LLC，CC BY-NC-SA 4.0。上游basilevh/gcd commit 761569f3d25f9abff448729d85c94ec710f18df2，代码GPLv3，pardom_direct_rgb权重CC BY-NC-SA 4.0。保留非商业和署名限制，未重新分发权重。视频SHA256见reports/gcd_direct/media_validation.json。
