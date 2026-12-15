# Flow Matching 推理加速

**[课程汇报讲稿与图表](docs/briefing.md)** · [完整实验表](results/tables/lab.csv) · [计时表](results/tables/lab-paired.csv) · [复现指南](docs/reproduction.md)

在 CIFAR-10 上固定 OT-CFM 权重，用五次网络调用完成 RK3 → RK2 采样。相对标准六次 Midpoint，动态方案在 H100 批量生成中**节时 16.28%**，FID 从 **11.432 降到 10.001**。调优后的六次 RK2 仍能达到更低的 FID。

| 每张图的网络调用次数 | 方法 | FID-50K ↓ | 生成耗时 ms/张 ↓ |
|---:|---|---:|---:|
| 10 | Euler | 11.978 | 13.554 |
| 6 | Midpoint | 11.432 | 8.182 |
| 6 | 调优固定 RK2 | 8.553 | 8.168 |
| 6 | **动态 RK2** | **8.268** | 8.155 |
| 5 | RK3 → RK2，原搜索方案 | 10.234 | 6.855 |
| 5 | RK3 → RK2，等分时间并调整末段系数 | 10.172 | 6.778 |
| 5 | **动态 RK3 → RK2** | **10.001** | 6.803 |

表中为两轮各 50,000 张的均值，包含部分历史记录。节时另用相同噪声交替测量六轮，每轮 4,096 张，取节时中位数。动态方案相对同预算的原搜索方案增加 0.45% 耗时，主要节时来自减少调用次数。

## 制作 PPT 时从这里开始

1. [研究问题、公式和讲解顺序](docs/briefing.md)给出七页主线、一页预算分配补充实验及答辩要点。
2. [采样点消融图](results/figures/lab-stages.svg)展示两档预算下网格与系数的作用。5 NFE 复筛与正式测试的排名发生变化，保留两个方案。
3. [路径选择图](results/figures/lab-routing.svg)和[同噪声样图](results/figures/lab-samples.png)展示动态匹配对照。相对批内错位，5 / 6 NFE 的 FID 分别降低 0.043 / 0.149。
4. [动态预算实验](results/tables/budget88.csv)检验哪些样本值得多算一次。这轮未达到预设的质量与节时要求。

## 核对数据与源码

```bash
python src/export_lab.py --check
python src/export_results.py --check
```

两条命令只需 Python 标准库，分别检查最新汇报材料和历史图表。完整入口见[主实验](src/lab.py)和[预算分配](src/adaptive88.py)。

[历史实验地图](docs/experiments.md) · [算法推导](docs/methods.md) · [阶段点预测](experiments/stage-points/README.md) · [AB 对照](experiments/matched-ab/README.md) · [后续问题](ROADMAP.md)
