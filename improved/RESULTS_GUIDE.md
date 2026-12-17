# 实验数据与作图

从项目根目录使用现有环境。先读 [pilot_summary.csv](../results/improved/pilot/pilot_summary.csv)，按 Dataset、Seed 和 Baseline 配对。仅纳入 Completed。基准目录为 results/reproduction/EXP-01 和 EXP-02。实验编号 01–03 为 ETTh1，04–06 为 Weather，组内顺序 R、A、RAF。汇总脚本重新读取文件，不训练。

|每组文件|用途|
|---|---|
|config.json、run.log|实际超参数、版本、首批梯度范数、验证末批 α 统计、早停记录|
|metrics.json、checkpoint.pth|指标和最佳验证权重 state_dict，CPU 加载时用 map_location='cpu', weights_only=True|
|training_log.csv|逐轮训练及验证 MSE、起始学习率和秒数。Epoch_Time 含验证和早停保存，Train_Only_Time 仅训练|
|predictions.npy、ground_truth.npy|float32，形状 N×96×1，按测试窗口顺序，末尾不足一批丢弃|
|prediction_samples.csv|首、中、末窗口的长表，索引从 0 开始，Step 从 1 开始|
|gate_statistics.csv|最佳模型测试前八批，每批分别统计完整 TGM 和 VGM 的 Sigmoid 输出，包括未直接送入预测头的部分|
|fusion_weights.npy|仅 A 和 RAF，前八批共 256 个窗口的 α，顺序与预测一致，实际乘数为 2α 和 2(1−α)|

测试误差 d=预测−真实，MSE=mean(d²)，MAE=mean(|d|)，对所有保留窗口及预测步等权。窗口彼此重叠。模型内部反归一化后仍为训练集 StandardScaler 尺度，换回物理量用 z×OT_scale+OT_mean。不同数据集不能直接按误差数值判断难度。

## Python 作图示例

```python
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path("results")
p = root/"improved/pilot/PILOT-03"
b = root/"reproduction/EXP-01"
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
y = np.load(p/"ground_truth.npy")
assert np.array_equal(y, np.load(b/"ground_truth.npy"))
steps = np.arange(1, y.shape[1]+1)
axes[1].plot(steps, y[0,:,0], label="OT", color="black")
for folder in (b, p):
    log = pd.read_csv(folder/"training_log.csv")
    for col in ("Train_Loss", "Validation_Loss"):
        axes[0].plot(log.Epoch, log[col], label=f"{folder.name} {col}")
    pred = np.load(folder/"predictions.npy")
    axes[1].plot(steps, pred[0,:,0], label=folder.name)
axes[0].set(xlabel="Epoch", ylabel="MSE", yscale="log")
axes[1].set(xlabel="Forecast step", ylabel="Standardized OT")
for ax in axes[:2]:
    ax.legend(fontsize=7)
alpha = np.load(p/"fusion_weights.npy")
axes[2].hist(alpha, bins=16)
axes[2].set(xlabel="Temporal alpha", ylabel="Windows")
axes[2].ticklabel_format(axis="x", useOffset=False)
fig.tight_layout()
fig.savefig("results/improved/example.png", dpi=160)
```

比较权重时同时标出均值、标准差和横轴范围，防止窄轴夸大差异。使用 Weather 时同时更换为 PILOT-06 和 EXP-02。测试前段样本存在时间相关性，不能代表全部季节。

## 效率

[tests.csv](../results/improved/tests.csv) 中 total、trainable、growth_pct 和 median_ms 用于同数据、同预测长度、同批量横向比较。max_error 仅双关闭行有意义。训练汇总中的 change_pct 为 (新值/基准−1)×100，负值表示减少。Training_Time 含早停前所有轮，Average_Epoch_Time 为总时长除以实际轮数，Inference_Time 为测试各批纯前向累计秒数，不含诊断。不同日期或负载下的墙钟耗时不宜解释为结构带来的加速。
