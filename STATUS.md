# 当前状态

[G3 受控扩量](docs/design/generation_first/g3/README.md)已完成。工程 PASS，扩量验收及 B 组六路收益均 FAIL。2944 组数据已冻结，两组各完成 1800 步。保留原六路基线 runs/g3_six_expanded/adapter.pt，无运行中任务。

[实验报告与盲评](reports/g3_growth/review.md)显示 B 组新测试平均 MAE 较 A 末点降低 3.22%，仅 2/4 段改善。第 2 段真值严重遮挡，其他三段平均优势消失。额外视图仅 1/4 段改善。

按预定规则停止扩量和续训。下一步评审 Follow 遮挡与侧向交通覆盖对评价的影响，保留本轮全部原始结果及划分。
