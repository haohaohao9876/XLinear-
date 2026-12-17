# 论文绘图数据指南

文件均位于 plot_data，UTF-8 BOM，首行为字段名。按 Dataset 和 Prediction_Length（步）分面，颜色固定对应 Model。Seed 表示随机种子。明细可按这四列回查 all_experiments.csv 的 Path。除非注明，均值为三个种子的等权均值。

|文件|字段和单位|使用建议与来源|
|---|---|---|
|mse.csv|MSE_mean，标准化 OT 平方|由逐组预测重算核验，分组柱图|
|mae.csv|MAE_mean，标准化 OT|同上，Weather 与 ETTh1 分轴|
|ablation.csv|MSE、MAE 的 mean 和 sd，Delta 为相对 X 的误差差值，vs_R、vs_A 为减去对应单模块值|按 X、R、A、RAF 排列，负差为改善|
|mse_improvement.csv|MSE_Improvement_pct，%|以 X 均值为基准，画零线，保留负值|
|mae_improvement.csv|MAE_Improvement_pct，%|同上，正值为误差降低|
|parameters.csv|Parameters、Trainable_Parameters、Added_Parameters 为个数，Growth_pct 为 %|检查点和模型计数，在总量图标注增量|
|training_time.csv|Training_s 为含验证和保存的总秒数，Epoch_s 为逐组平均轮秒再取均值，Epochs_mean 为轮数|来自训练日志和 metrics，负载不同，配合轮数阅读|
|inference_time.csv|Batch_ms_mean、median、std 分别为均值、中位数、样本标准差，单位毫秒/16 窗，count 为次数|来自 timing_trials，按任务比较，勿用历史总推理时间作加速比|
|error_bars.csv|两指标 mean ± sd，N 为种子数|样本标准差分母 N−1，非置信区间|
|loss.csv|Epoch 从 1 开始，Train_Loss 和 Validation_Loss 为 MSE，Learning_Rate 为轮初值，Epoch_Time 和 Train_Only_Time 为秒|来自 training_log，逐种子画线，早停后留空|
|prediction_curves.csv|Sample_Index 从 0 开始，Step 从 1 开始，Date 为原始时间，Variable 为 OT，Ground_Truth 与四个模型列同尺度|来自 npy，按任务、种子、窗号分组，横轴 Step，勿连接不同窗口。原尺度可乘 OT_scale 再加 OT_mean|
|fusion_distribution.csv|Alpha 为逐窗时间支权重系数，Date 为首个预测时间，Window_MSE 为窗内均方误差|最佳权重全测试回放，分种子画直方图或箱线图，注明横轴范围|
|gates.csv|Temporal_Sigmoid 为目标半支平均门值，Raw_Gated_Abs 为相加前平均绝对值，Output_Abs 为融合前实际幅值，Output_SD 为逐窗幅值样本标准差，Output_MSE_r 为 Pearson 相关，Replay_Max_Error 为预测回放最大绝对差，Windows 为窗数|全测试回放，按种子配对，对比无量纲内部幅值和门值时分轴|

原始训练时长和历史推理时长见 all_experiments 的 Training_Time、Inference_Time，单位秒。改善率为 100 ×（基准均值 − 模型均值）/ 基准均值。时间窗口重叠，不能当成独立重复实验。
