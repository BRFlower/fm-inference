# Flow Matching 推理加速

在 CIFAR-10 上固定预训练 OT-CFM 的权重，研究如何用更少的速度网络调用生成图像。我们比较了固定求解器、按样本选择积分路径和按样本分配计算预算三种策略。

[五组实验与数据来源](docs/experiments.md) · [算法推导与历史实验计划](docs/methods.md) · [复现指南](docs/reproduction.md) · [待验证问题](ROADMAP.md)

## 主要结果

**相对标准 Midpoint，固定 RK3 + RK2 每张图少调用一次网络，批量生成节时 16.21%，FID 从 11.432 降到 10.234。** 这组结果仅使用离线选定的参数。若允许每张图调用六次，调优固定 RK2 的 FID 更低，达到 8.553。

| 每张图的模型调用次数（NFE） | 固定求解器 | FID-50K ↓ | 生成耗时（ms/张）↓ |
|---:|---|---:|---:|
| 5 | Euler | 22.698 | 6.794 |
| 5 | **RK3 + RK2** | **10.234** | 6.855 |
| 6 | Euler | 18.510 | 8.180 |
| 6 | Midpoint | 11.432 | 8.182 |
| 6 | **RK2 路线 1** | 8.771 | 8.219 |
| 6 | **调优固定 RK2** | **8.553** | 8.168 |

![两轮 5 万张评测的均值。横轴为每张图的生成耗时，纵轴为 FID，越靠左下越好。标签末尾为 NFE。](results/figures/solvers.svg)

两组独立噪声，每组 50,000 张。表中为两轮均值，耗时只计 H100 上的 FP32 图像生成。另一次交替计时每轮生成 4,096 张，RK3 + RK2 相比 Midpoint 六轮均更快，节时中位数为 16.66%。[逐种子结果](results/tables/solvers.csv) · [配对计时](results/tables/paired.csv)

## 怎样读其他实验

| 问题 | 目前的证据 |
|---|---|
| 哪个参数最重要？ | [固定求解器搜索](docs/experiments.md#02-阶数与系数)找到了有效组合，时间节点和阶段系数的独立贡献仍需验证。 |
| 同样调用六次，能按样本选路线吗？ | [单独的 50k 对照](results/tables/routing.csv)中，动态 RK2 的 FID 为 8.260，调优固定 RK2 为 8.541。 |
| 混合不同预算是否更划算？ | [跨预算对照](results/tables/frontier.csv)中，固定混合用平均 5.8 次调用得到 8.323，优于同轮六次动态 RK2 的 8.418。 |
| 能预测哪些图值得多算一次吗？ | [预算分配实验](results/tables/allocation.csv)尚未稳定超过随机分配。先看固定预算对照，再看动态策略的额外收益。 |

各行使用不同实验面板。比较小幅 FID 差异时，请使用同一行链接中的配对结果。[阶段点实验](experiments/stage-points/README.md)和 [AB2 / AB3 实验](experiments/matched-ab/README.md)另含合成场、终点误差及小规模图像对照。

## 快速核查

从仓库根目录运行以下命令即可离线复算主表均值与配对节时，并检查七张 CSV 和图表。只依赖 Python 标准库。

```bash
python src/export_results.py --check
```

[复现指南](docs/reproduction.md)提供 CPU 流程测试、正式 GPU 评测和原有实验入口。
