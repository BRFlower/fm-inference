# Flow Matching 推理实验

实验使用预训练的 CIFAR-10 OT-CFM 速度场 `vθ(x,t)`，固定模型权重，调整生成阶段从噪声到图像的 ODE 积分过程。NFE 指每张图调用速度网络的次数，FID 衡量生成样本与真实 CIFAR-10 训练集的特征分布差异。前三个实验比较逐样本路由、固定求解器和跨预算混合。后续阶段点实验用终点 RMS 衡量数值误差，研究能否复用已有速度评估。

## 1. 逐样本 RK2 路由

每张图共用 6 次速度评估。前 3 次先完成固定的第一步，再计算第二步的起始速度。从这些已有计算中提取 10 个信号，包括速度变化、端点漂移、状态与速度的 RMS、低频能量和越界比例。线性选择器根据这些信号，为每个样本决定剩余积分路线。

一条路线由中间时间点 $u$ 和两段 RK2 的阶段位置 $a,b$ 指定。对长度为 $h$ 的一步，阶段位置为 $a$ 时，更新为

$$
k_1=v_\theta(x,t),\qquad k_2=v_\theta(x+ahk_1,t+ah),\qquad
x_{\mathrm{next}}=x+h\left[k_1+\frac{k_2-k_1}{2a}\right].
$$

$a=0.5$ 对应中点法。校准时，对同一批噪声预计算 18 条候选路线的 Inception 特征，按固定路线的校准 FID 筛出子集，并保留历史固定路线。选择器用各样本的路线概率加权得到特征均值与协方差，再用可微 FID 学习路线分配。独立评测时实际执行选中的路线，同一批内的样本可以使用不同时间标签。实现了最佳固定路线、只学全局比例的混合、只用端点漂移的选择器，以及保持路线计数的批内打乱对照。

代码见 [midpoint_router.py](src/midpoint_router.py)。`route_prefix` 提取信号，`train_snapshots` 校准选择器，`routed_sample` 执行逐样本采样。

## 2. 固定求解器搜索

在 5、6、7、8 NFE 四个预算下分别搜索固定求解器。每个区间可用 Euler、RK2 或三次网络评估的 Bogacki–Shampine 三阶更新。搜索变量包括各区间的方法、积分时间节点和 RK2 阶段位置。先按每档相同的搜索调用上限筛候选，再用独立噪声选定每档配置。

最终用共同初始噪声评估调优后的固定求解器和已冻结的路由，记录 FID、NFE 和 GPU 配对计时。代码见 [midpoint_frontier.py](src/midpoint_frontier.py)。

## 3. 跨预算非自适应混合

将上一阶段的 4 个固定求解器与 7 条固定 6 NFE 路线合成候选集合。用与轨迹无关的随机分配决定每张图运行哪个候选，在 5.8–7.0 的 12 个平均 NFE 档位上优化权重。若第 $j$ 条路线的比例是 $w_j$、单图调用次数是 $c_j$，则平均成本为 $\sum_j w_jc_j$。优化用混合后的 Inception 特征一阶矩和二阶矩计算 FID，并用独立面板实际生成的 FID 选择候选。

校准与选择各用 4096 个噪声，之后使用新的 10,000 个噪声筛选、再用新的 50,000 个噪声复核入围配置。正式采样按比例确定各路线样本数，随机分配后按路线批量生成。记录实际平均 NFE、FID、分组生成耗时和单路线配对计时的加权估计。代码见 [midpoint_crossbudget.py](src/midpoint_crossbudget.py)。

## 4. RK2 阶段点与历史速度复用

- **固定查询时间和更新权重，只替换阶段状态。** 在 18 条原始路线和三个合成速度场上，比较普通 RK2、历史状态预测和高精度参考阶段点。阶段状态更接近真实轨迹时，最终的积分误差可能变大，因为阶段预测偏差和积分公式误差可能部分抵消。高精度阶段点只用于离线诊断。
- **用历史速度省一次查询。** 在第二段采用中点法的 10 条路线中，用上段平均速度预测阶段点，省去第二段起点的速度查询。和同路线的 6 NFE 方案相比，5 NFE 在两个合成场上降低了终点误差中位数，在第三个场上误差增大。OT-CFM 数值误差、CIFAR-10 FID 和 GPU 耗时仍待实测。

CPU 复现命令如下。输出目录需为新路径。

```bash
python src/stage_point_study.py --out runs/stage-points --samples 192 --reference-steps 96
```

[实验报告与 OT-CFM 试跑命令](experiments/stage-points/README.md) · [结果汇总](experiments/stage-points/synthetic/summary.csv) · [局部配对记录](experiments/stage-points/synthetic/local.csv.gz) · [全程配对记录](experiments/stage-points/synthetic/full.csv.gz)

## CIFAR-10 推理实验的运行与数据

从项目根目录运行。建议使用 Python 3.11，正式实验使用支持 CUDA 的 PyTorch。原评测环境为 H100、FP32、PyTorch 2.6.0+cu124。首次正式运行会下载公开发布的 OT-CFM 权重与 FID 评估资源。

```bash
python -m pip install -r src/requirements.txt
python src/midpoint_crossbudget.py smoke --device cpu
```

用包内原始结果作为上游输入，可以分别复跑三个阶段。

```bash
python src/midpoint_router.py run --device cuda \
  --baseline results/fm-v4-results.zip \
  --drift results/fm-midpoint-drift-results.zip --out runs/router

python src/midpoint_frontier.py run --device cuda --force-full \
  --baseline results/fm-v4-results.zip \
  --router results/fm-midpoint-router-results.zip --out runs/frontier

python src/midpoint_crossbudget.py run --device cuda \
  --baseline results/fm-v4-results.zip \
  --frontier results/fm-midpoint-frontier-results.zip --out runs/crossbudget
```

原始实验记录在 `results/`。v8.0 的 `confirm_metrics.csv` 保存逐样本路由与对照的验证结果。v8.1 的 `full_frontier.csv` 保存固定预算对照。v8.2 的 `full_metrics.json` 保存路由与混合的 50k 指标，`selected_mixtures.csv` 保存各预算使用的权重，`timing_raw.csv` 保存配对计时明细。v4 和 v7.2 结果包提供复现所用的上游配置。
