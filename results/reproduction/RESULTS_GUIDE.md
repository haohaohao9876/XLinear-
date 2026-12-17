# 结果使用指南

EXP-01 至 EXP-04 是种子 2025，后缀 _2026 和 _2027 是独立重复。smoke 只验证流程。smoke_failed_memory 保留第一次测内存出错的记录。两者均排除在统计之外。只用 Status 为 Completed 的记录。

|文件|用途|
|---|---|
|config.json|实际超参数、数据路径、版本和设备|
|training_log.csv|每行一轮，训练与验证 MSE、实际学习率、含验证和保存的轮时、纯训练时间|
|checkpoint.pth|验证集 MSE 最小的 state_dict，同分保留最后一次，需用相同配置建模|
|run.log|加载窗口总数、逐轮日志、早停计数、结果或异常|
|metrics.json|最终测试指标、参数量、计时、最佳轮、实际测试窗口数、OT 的训练集变换参数|
|predictions.npy、ground_truth.npy|float32，形状 [保留窗口数,H,1]，按原行序，每个窗口向前移动一行|
|prediction_samples.csv|首、中、末窗口的完整连续 H 步，Sample_Index 从 0 起，Step 从 1 起|
|reproduction_summary.csv|每组每种子一行，含状态和实测指标|
|paper_comparison.csv|2025 单种子减去论文表 2 的三位小数，正数表示误差较大|
|seed_statistics.csv|各组完成数、跨种子平均值和样本标准差（ddof=1）、平均训练秒数|

MSE 为平方误差均值，更敏感于大偏差。MAE 为绝对误差均值。两者越低越好。对所有保留窗口、预测步一同平均，重叠时间点会以不同预测起点重复参与评分。数据加载器丢弃不足一个批量的尾部。不得把这些重叠窗口直接首尾相连当作一条时间线。

## 在项目根目录用 .venv 读取与绘图

以下片段依次执行。默认使用训练集标准化后的 OT，模型已撤销自身窗口归一化。展示原始单位时对预测和真值同时使用 `z * m["OT_scale"] + m["OT_mean"]`。论文对照保留标准化值。

```python
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path("results/reproduction")
folder = root / "EXP-01"
m = json.loads((folder / "metrics.json").read_text())
log = pd.read_csv(folder / "training_log.csv")
p = np.load(folder / "predictions.npy")
y = np.load(folder / "ground_truth.npy")
print(p.shape, np.mean((p-y)**2), np.mean(abs(p-y)))
ax = log.plot(x="Epoch", y=["Train_Loss","Validation_Loss"], ylabel="MSE")
ax.axvline(m["Best_Epoch"], color="gray", linestyle="--")
plt.show()
```

Weather 可用对数纵轴同时查看量级不同的损失。画单次多步预测时固定一个窗口。也可读取样本 CSV 后按 Sample_Index 筛选，再用 Step 作横轴。

```python
i = len(y)//2
steps = np.arange(1, y.shape[1]+1)
fig, ax = plt.subplots()
ax.plot(steps, y[i,:,0], label="Actual")
ax.plot(steps, p[i,:,0], label="XLinear")
ax.set(xlabel="Forecast step", ylabel="OT (standardized)", title=f"Window {i}")
ax.legend()
plt.show()
```

测试起始行 ETTh1 为 11520，Weather 为 42157。原 CSV 去表头后从零计数，第 i 个窗口第 k 步对应起始行 + i + k − 1。Weather 存在重复和缺失时间，标注真实时间请按行读取 date。

```python
cmp = pd.read_csv(root/"paper_comparison.csv")
for ds, group in cmp.groupby("Dataset"):
    fig, axes = plt.subplots(1, 2, figsize=(9,3))
    for ax, key in zip(axes, ["MSE","MAE"]):
        group.plot.bar(x="Prediction_Length", y=["Paper_"+key,"Reproduced_"+key],
                       ax=ax, rot=0, title=ds+" "+key)
    fig.tight_layout()
    plt.show()
```

分别给两套数据设纵轴。若展示稳定性，用 seed_statistics.csv 中的均值和标准差画误差棒，标明 N，避免当成置信区间或表 2 的单次成绩。

## 效率分析

时间均为秒。Training_Time 从训练循环前至最后一次验证、保存及日志完成，不含模型构建、数据初始化和最终测试。Average_Epoch_Time 为总时间除实际 Epochs。Inference_Time 只累计测试前向，除 Test_Windows 可得每窗口平均秒数。Parameters 与 Trainable_Parameters 分别表示全部和参与训练的标量个数。Peak_Working_Set_MiB 是 Windows 进程截至训练结束的峰值工作集，同一进程连续运行会包含前一实验的历史峰值。

并行作业共享 CPU，耗时反映当时负载。若比较模型速度，请固定线程、批量、数据、预测长度和并发度，最好单进程重复测量。早停会改变总耗时，同时报告每轮时间与实际轮数。
