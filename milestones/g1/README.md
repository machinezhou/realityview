# G1：RGB到新视角的生成链路

2026-12-15完成。**工程运行通过，画质/忠实度尚未通过。** 每段14帧、1.4秒、10fps；左侧输入RGB，右侧GCD生成结果，每侧384×256。保持原始短片，不以重复播放冒充长视频。

- [官方ParallelDomain样本对照](gcd-official-comparison-14frames.mp4)
- [AV2真实场景零样本对照](gcd-av2-comparison-14frames.mp4)
- [完整审查与限制](../../reports/gcd/review.md)

模型从前视逐渐抬升到预设后上方目标。局部模糊、车体颗粒、建筑/行人变形仍明显，全程固定Follow未验证。仅RGB推理，无LiDAR、pose、boxes、旧渲染或3D车模。生成自车外观不是实际车模或身份恢复。

上游basilevh/gcd commit `761569f3d25f9abff448729d85c94ec710f18df2`，代码GPLv3；pardom_gradual_rgb模型CC BY-NC-SA 4.0。官方输入来自上游eval/gradio_examples/pd_scn00506.mp4（ParallelDomain-4D，CC BY-NC 4.0）；真实输入为AV2 Sensor val log d5fa4d54-74ba-369c-a758-636441ad7f07，©2021 Argo AI LLC，CC BY-NC-SA 4.0。保留非商业及署名限制；本目录不重新分发权重。

官方视频SHA256：b1e198db4e08694411f4caeef7f61580d46088de74226e0f89d14d2260957016。AV2视频SHA256：b080cf7d666360f290bca5c1dc2a52af4fabd354ff7e16a6d84a3f2c2763c449。
