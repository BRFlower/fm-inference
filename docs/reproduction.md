# 复现指南

[首页](../README.md) · [实验地图](experiments.md) · [原有算法与运行命令](methods.md)

所有命令从仓库根目录执行。原始归档保存在 `results/`，新运行写入 `runs/`。仓库根目录的 `fm-midpoint-crossbudget-smoke/` 是历史合成测试，不能作为正式图像结果。

## 当前汇报实验

```bash
python src/export_lab.py --check
```

不加 --check 可从正式归档重新导出 CSV、两张 SVG 和原始样图。程序从逐种子 JSON 校验 24 组主实验和 23 组预算实验的均值，从逐轮耗时复算 15 组配对中位数。原始数据见 [Lab](../results/fm-lab-results.zip) 与 [v8.8](../results/fm-adaptive-v8.8-results.zip)。

安装下方 GPU 环境依赖后，可分别执行以下命令。check 仅核验上游归档，smoke 用合成场跑通流程，run 才生成正式结果。首次正式运行需联网下载模型与统计文件或准备好缓存。

```bash
python src/lab.py check --baseline results/fm-v4-results.zip --context results/fm-midpoint-context-mixture-results.zip
python src/lab.py smoke --out runs/lab-smoke
python src/lab.py run --baseline results/fm-v4-results.zip --context results/fm-midpoint-context-mixture-results.zip --out runs/lab --no-reuse
```

主实验先写 core-only.zip（20 组），再拟合五次路由。等待 runs/lab/fm-lab-results.zip 中 status.json 的 stage 为 complete_full 且 smoke 为 false。--no-reuse 跳过外部旧缓存，同一目录仍会续跑已完成单元。需全新运行时换输出目录。原实验复用项见 reused.json，完整重跑的时间和个别数值可能浮动。

独立的预算分配实验可按需运行，耗时较长。

```bash
python src/adaptive88.py check --baseline results/fm-v4-results.zip --context results/fm-midpoint-context-mixture-results.zip
python src/adaptive88.py smoke --out runs/budget-smoke
python src/adaptive88.py run --baseline results/fm-v4-results.zip --context results/fm-midpoint-context-mixture-results.zip --out runs/budget --no-reuse
```

## 1. 离线核对历史数字

使用 Python 3.11，无需 GPU 或网络。

```bash
python src/export_results.py --check
```

脚本读取归档中完整精度的数据，复算主表的两轮均值与配对节时，并比较生成的表格及图表与仓库版本。需要重新导出时去掉 `--check`。各表对应的归档成员见 [SOURCES](../src/export_results.py)。

## 2. 测试推理流程

```bash
python -m pip install -r src/requirements.txt
python src/rk_audit.py smoke --device cpu
```

默认输出到 `runs/rk-smoke/`。该流程使用合成速度场及特征，仅检查调用次数、生成、指标和计时流程。

## 3. 重跑历史 RK Audit 六组实验

推荐环境为单张 H100、Python 3.11、PyTorch 2.6.0+cu124、FP32。首次运行需要下载公开的 TorchCFM 模型与 FID 资源。使用 `--no-download` 可要求所有资源已在本地。

```bash
python src/rk_audit.py run --device cuda --out runs/rk-audit
```

[复现实验入口](../src/rk_audit.py)从 RK Audit 归档读取固定参数，使用仓库中已有的模型加载、积分与 FID 实现。它不重跑离线搜索。共六种方案，每种两个种子，每个种子 50,000 张。另有 4,096 张配对计时，预热后交替顺序测六轮。实际 GPU 负载会影响耗时。

- `metrics.csv` 每个方案每个种子一行，按方法分别平均 fid 与 ms_image 即可对应主表。
- `paired.csv` 为 RK32 相比各参照的节时百分比，正数表示更快。
- 同一输出目录可续跑已完成的整组。需要全新测量时使用新的输出目录。合成测试和正式运行请使用不同目录。

## 4. 其他实验

- [原有运行命令](methods.md#cifar-10-推理实验的运行与数据)覆盖逐样本 RK2 路由、固定求解器搜索和跨预算混合。
- [AB 实验](../experiments/matched-ab/README.md)和[阶段点实验](../experiments/stage-points/README.md)沿用各自的命令。
- v8.3、v8.4、v8.6、v8.7 在本仓库提供原始结果与配置。当前离线工具可以核查表格，本次也补入了主实验依赖的上游模块，历史版本未逐个重跑。
