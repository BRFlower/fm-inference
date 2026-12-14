# 实验地图

[返回首页](../README.md) · [复现指南](reproduction.md) · [方法与推导](methods.md)

**最新汇报请看[双种子消融与动态选择](briefing.md)**。下文按历史实验分别记录，旧表与最新实验有重叠。最新原始归档为 [Lab](../results/fm-lab-results.zip) 和 [v8.8](../results/fm-adaptive-v8.8-results.zip)。

## 01 固定求解器对照

[六组结果](../results/tables/solvers.csv) · [配对计时](../results/tables/paired.csv) · [原始归档](../results/fm-rk-audit-results.zip)

主表统一使用 TorchCFM 官方 400k OT-CFM EMA、CIFAR-10 训练集参考统计和 clean-fid 的 legacy_tensorflow 模式。两个评测种子为 205001 和 205002。每个种子下六种方法共用初始噪声，第二轮反向运行。FID 衡量生成分布与真实分布的特征差异，越低越好。

- 同为 5 NFE，RK3 + RK2 比 Euler 的平均 FID 低 12.464，耗时接近。
- 同为 6 NFE，调优 RK2 比 Midpoint 的平均 FID 低 2.879。
- 跨预算比较时，RK3 + RK2 相比 Midpoint 节时 16.21%，相对调优 RK2 的 FID 则高 1.681。

批量节时取 1 减去两种方法平均单图耗时之比。配对节时先逐轮取比值，再取六轮中位数。均排除特征提取、FID 计算、离线搜索与模型加载，不能据此推出单张请求延迟。

## 02 阶数与系数

[固定求解器实现](../src/midpoint_frontier.py) · [搜索归档](../results/fm-midpoint-frontier-results.zip) · [历史速度复用](../experiments/matched-ab/README.md)

| 归档名称 | 时间节点 | 每段阶数 | RK2 阶段系数 |
|---|---|---|---|
| RK32 | 0, 0.4631, 1 | 3, 2 | 0.825 |
| route1 | 0, 0.3660, 0.7600, 1 | 2, 2, 2 | 0.5, 0.5, 0.85 |
| tuned6 | 0, 0.3660, 0.8329, 1 | 2, 2, 2 | 0.5, 0.5, 0.8 |

节点值按四位小数展示，精确配置见主表归档中的 `solvers.json`。RK32 先用三次速度评估做 Bogacki–Shampine 三阶更新，再用两次评估做二阶更新。无在线选择器。分界点决定在哪结束第一段，阶段系数决定在第二段哪里查询速度。

在搜索归档的 `fixed_5_search/selection.json` 中，固定系数 0.825 后，分界点从 0.5 换到 0.4631，4,096 张选参 FID 从 16.2345 降至 16.1530。该面板参与选参，后续两轮 50k 消融中，等分的平均 FID 为 10.172，优于原分界点的 10.234。

[阶段点研究](../experiments/stage-points/README.md)关注积分误差。AB3 在部分小样本实验中更接近高精度参考轨迹，但 256 张 FID 与终点 RMS 的排序不同。256 张 FID 只用于同批筛选。

## 03 动态路径选择

[路由实现](../src/midpoint_router.py) · [同轮对照表](../results/tables/routing.csv)

固定每张图调用六次，共用前三次评估，提取轨迹信号，从 18 条候选路线中筛选并学习后续路线。种子 202693 的 50k 对照中，固定 RK2、全局路线混合、打乱路线和动态选择的 FID 依次为 8.541、8.427、8.418、8.260。打乱对照保留路线计数，用来检验样本与路线的对应关系。此处检验同预算质量，未证明额外加速。

## 04 跨预算混合

[固定混合与路由](../results/tables/frontier.csv) · [混合分布联合校准](../results/tables/mixture.csv)

固定混合在生成前分配各求解器的比例。平均 NFE 允许为小数，例如一半图像用五次、一半用六次，平均就是 5.5。不同预算的路线可互补生成分布偏差。种子 202698 上，固定混合在平均 6 NFE 得到 FID 7.935，同轮动态 RK2 为 8.418。

后续在混合分布上重新校准六次分支。5.5 NFE 下，固定双分支为 8.736，联合校准后为 8.682。5.45 NFE 的方案与一组 5.5 NFE 旧固定混合在 FID 上接近，配对节时仅 0.74%，整批节时约 0.08%。这些数据尚不足以证明对强混合基线有稳定的额外加速。

## 05 动态预算分配

[双种子正式结果](../results/tables/allocation.csv) · [Oracle 诊断](../results/tables/oracle.csv)

`static` 固定路线并随机分配预算，`budget` 启用预算预测，`dual` 启用两条分支的路线选择，`joint` 同时启用两项。名称中的 1 或 2 表示共享前缀的调用次数。应在相同前缀和相同预算下比较。

平均 5.5 NFE、共享一次调用时，上述四种策略两轮平均 FID 为 8.778、8.804、9.520、9.746。新策略发生退化。后续纯五次动态选路已完成，详见[汇报](briefing.md)。

Oracle 可见未来输出，并在同一批 4,096 个样本上搜索分配。预算优化有效，但部分联合搜索未找到改善。该结果受样本内优化和搜索算法限制，不能用作部署性能或严格上界。

## 归档索引

| 记录 | 查阅内容 |
|---|---|
| [v4](../results/fm-v4-results.zip) / [v7.2](../results/fm-midpoint-drift-results.zip) | 模型权重与评测协议、漂移特征实验 |
| [v8.0](../results/fm-midpoint-router-results.zip) / [v8.1](../results/fm-midpoint-frontier-results.zip) | 路由校准、固定搜索及同预算 50k 确认 |
| [v8.2](../results/fm-midpoint-crossbudget-results.zip) | 跨预算固定混合与路由复测 |
| [v8.3](../results/fm-midpoint-budget-router-results.zip) | 预算分配初筛，未通过质量筛选 |
| [v8.4](../results/fm-midpoint-hybrid-mixture-results.zip) / [v8.6](../results/fm-midpoint-context-mixture-results.zip) | 旧路由混合、联合分布校准和分组计时 |
| [v8.7](../results/fm-adaptive-v8.7-results.zip) | 动态预算、双分支消融、Oracle |
| [RK Audit](../results/fm-rk-audit-results.zip) | 早期双种子评测、精确配置和配对原始计时 |
