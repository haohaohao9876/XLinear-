# RAF-XLinear 小组成果交接

**课题**　基于残差门控与自适应特征融合的轻量级时间序列预测方法研究  
**交接范围**　论文实验章节、论文及答辩配图、答辩 PPT。本文的图号和页序为建议，便于三位组员相互引用。

**统一结论**　RAF-XLinear 在四项任务中的三项取得最低平均 MSE 和 MAE。Weather 96 步收益最大，Weather 192 步三个种子均退化。残差路径贡献了主要收益。联合模型增加 33 个参数，实测 CPU 每批平均推理延迟增加 5.61%～8.80%。

## 1. 文件怎么分发

请保留项目相对目录。三位组员共享本文件所在的 `results/analysis/`（含 `plot_data/`）。另附下表链接的协议和模型说明。只需核对原始权重时，再按 [实验索引](../improved/formal/manifest.csv) 的 `Path` 从项目根目录找对应实验。绘图和做 PPT 无需重训。

|分工|优先打开|补充依据|交给下一位组员的内容|
|---|---|---|---|
|论文撰写|[正式报告](FINAL_EXPERIMENT_REPORT.md)、[协议](../improved/formal/PROTOCOL.md)、[验证记录](EXPERIMENT_VALIDATION.md)|[原论文分析](../../reproduction/PAPER_ANALYSIS.md)、[改进设计](../../improved/IMPROVEMENT_DESIGN.md)、第 3 节各统计表|实验设置、带标准差的结果表、消融和局限性段落，确认图题与数值|
|绘图|[绘图指南](PLOT_DATA_GUIDE.md)、[13 份数据](plot_data/)、第 4 节字段表|[结构绘图说明](../../improved/MODEL_DRAWING_GUIDE.md)、[解释性分析](INTERPRETABILITY_ANALYSIS.md)|建议按图号交付可编辑源文件、论文矢量图和 PPT 用 PNG，附数据文件名、筛选条件、单位和图注|
|PPT 制作|[正式报告](FINAL_EXPERIMENT_REPORT.md)、[改善率](improvement_summary.csv)、[效率表](efficiency_summary.csv)、第 5 节页序|绘图组定稿图、[逐种子配对结果](paired_differences.csv)、[验证记录](EXPERIMENT_VALIDATION.md)|答辩页、讲稿及备用数据页，末页同时说明收益、退化和成本|

正式数字统一取本目录 CSV。[逐组记录](all_experiments.csv) 可按 `Dataset + Prediction_Length + Model + Seed` 回查。复现和初试报告用于说明实验沿革，不能把初试的单种子结果当作三种子均值，也不要把已复用实验再计一次。

## 2. 三份成果共用的数字

共 4 个模型 × 2 个数据集 × 2 个预测长度 × 3 个种子 = **48 组**，含 12 组复现、6 组初试和 30 组新增训练。全量回放 48 份检查点，预测最大绝对差为 0，重建标签与保存值完全一致。消融和正式对比使用同一批实验。

下表每个模型单元格依次为 **MSE / MAE**，越小越好。末列是 RAF 相对 X 的 **MSE / MAE 改善率**。数据来自 [三种子汇总](comparison_summary.csv) 和 [改善率表](improvement_summary.csv)。

|任务|XLinear|R-XLinear|A-XLinear|RAF-XLinear|RAF 改善率|
|---|---|---|---|---|---|
|ETTh1 · 96|0.05588610 / 0.17943017|0.05554544 / 0.17851313|0.05588060 / 0.17941361|**0.05544721 / 0.17847097**|+0.7853% / +0.5346%|
|ETTh1 · 192|0.07185034 / 0.20340733|0.07160718 / 0.20249738|0.07184817 / 0.20340502|**0.07145376 / 0.20219651**|+0.5520% / +0.5953%|
|Weather · 96|0.00132765 / 0.02651766|0.00128372 / 0.02593987|0.00132828 / 0.02652154|**0.00128325 / 0.02593716**|+3.3443% / +2.1891%|
|Weather · 192|**0.00146875 / 0.02860381**|0.00150613 / 0.02892417|0.00146875 / 0.02860390|0.00150634 / 0.02892596|−2.5593% / −1.1262%|

改善率 = 100 ×（基准均值 − 模型均值）/ 基准均值。先按三个种子取均值，再用未舍入值计算。Weather 192 步的 A 与 X 的 MSE 显示相同，实际 A 高约 7.49×10⁻⁹，不能标为并列最优。

## 3. 论文组如何组织证据

|章节|应写内容|取数位置|
|---|---|---|
|方法|X 为原模型，R 仅加目标时间支残差，A 仅加自适应融合，RAF 同时开启。时间支和跨变量支分别乘 2α 和 2(1−α) 后拼接|[改进设计](../../improved/IMPROVEMENT_DESIGN.md)、[模型源码](../../improved/models/RAF_XLinear.py)|
|实验设置|输入 96 步，预测 96/192 步 OT。ETTh1 为 7 路历史输入，训练/验证/测试 8640/2880/2880 行。Weather 为 21 路，36887/5270/10539 行。仅在训练段拟合标准化器，按验证 MSE 选权重|[冻结协议](../improved/formal/PROTOCOL.md) 含各任务批量、学习率、轮数、耐心和线程配置|
|对比与稳定性|四项任务全部列出。每格报告均值 ± 样本标准差，种子 2025、2026、2027，标准差分母为 2。两项误差均在训练集标准化尺度上计算|[汇总表](comparison_summary.csv) 的 `MSE_mean`、`MSE_sd`、`MAE_mean`、`MAE_sd`、`N`，另查 [配对差](paired_differences.csv)|
|消融|先比 R 与 X、A 与 X，再比 RAF 与 R、RAF 与 A。Weather 96 的 R 已降低 MSE 3.3091%，RAF 降低 3.3443%，两者相差约 0.0352 个百分点|[消融表](ablation_summary.csv) 中 RAF 行的 `MSE_vs_R`、`MAE_vs_R`、`MSE_vs_A`、`MAE_vs_A`，负值表示 RAF 误差更低|
|参数与效率|R 新增 0，A 和 RAF 新增 33，增幅 0.00245%～0.02563%。报告同任务 CPU 延迟与训练轮数|[效率表](efficiency_summary.csv) 的 `Added_Parameters`、`Growth_pct`、`Batch_ms_mean`、`Latency_change_pct`、`Training_s`、`Epochs_mean`|
|解释与讨论|RAF 的平均 α 在 ETTh1 从 96 步的 0.475 变到 192 步的 0.343，Weather 从 0.487 变到 0.501。Weather 192 的融合前幅值由 X 的 0.215 增至 RAF 的 0.637，但误差上升|[融合统计](fusion_weight_summary.csv) 的 `Mean`、`SD`、`Extreme_Fraction`、`Alpha_MSE_r` 和 [门控统计](gate_statistics_summary.csv) 的 `Output_Abs`、`Output_MSE_r`，先分种子统计再等权平均|

## 4. 绘图组逐图取数

CSV 编码为 UTF-8 BOM。所有图先按 `Dataset` 和 `Prediction_Length` 区分四个任务。默认按 `Model` 固定顺序 XLinear、R-XLinear、A-XLinear、RAF-XLinear，颜色跨图一致。图 11 的模型名直接是列名。图 12 只有 A 和 RAF。柱图从零起，微小差异可另用带零线的差值图展示。

|图号与用途|CSV|横轴、分组和纵轴字段|图注及注意事项|
|---|---|---|---|
|01 · MSE 对比|[mse.csv](plot_data/mse.csv)|横轴 `Model`，纵轴 `MSE_mean`，误差棒 `MSE_sd`|标准化 OT 平方，按数据集分面|
|02 · MAE 对比|[mae.csv](plot_data/mae.csv)|横轴 `Model`，纵轴 `MAE_mean`，误差棒 `MAE_sd`|标准化 OT，与图 01 分轴|
|03 · 模块消融|[ablation.csv](plot_data/ablation.csv)|横轴 `Model`，两面板画 `MSE_Delta`、`MAE_Delta`，可标 RAF 的 `MSE_vs_R`、`MAE_vs_R`|差值为当前模型减参照模型，低于零表示改善。X、R、A、RAF 开关依次为关关、开关、关开、开开|
|04 · MSE 改善率|[mse_improvement.csv](plot_data/mse_improvement.csv)|横轴任务，按 `Model` 分组，纵轴 `MSE_Improvement_pct`|单位 %，X 作为零线，保留负柱|
|05 · MAE 改善率|[mae_improvement.csv](plot_data/mae_improvement.csv)|横轴任务，按 `Model` 分组，纵轴 `MAE_Improvement_pct`|与图 04 共用颜色。两图数据已乘 100，勿再次乘 100|
|06 · 参数量|[parameters.csv](plot_data/parameters.csv)|横轴 `Model`，纵轴 `Parameters`，核对 `Trainable_Parameters`，标 `Added_Parameters`、`Growth_pct`|单位为个，建议直接标 +0、+33，避免总量图看不出差异|
|07 · 训练成本|[training_time.csv](plot_data/training_time.csv)|横轴 `Model`，纵轴 `Training_s`，另画 `Epoch_s`，标注 `Epochs_mean`|总秒数含验证和保存。每轮秒数与总秒数分开，保留早停信息|
|08 · CPU 推理|[inference_time.csv](plot_data/inference_time.csv)|横轴 `Model`，纵轴 `Batch_ms_mean`，可加 `Batch_ms_median`、`Batch_ms_std`，核对 `Batch_ms_count`|毫秒/16 窗。每模型每任务 150 次，计时波动与种子间误差波动分开标注|
|09 · 种子稳定性|[error_bars.csv](plot_data/error_bars.csv)|横轴 `Model`，两面板分别画 `MSE_mean` ± `MSE_sd`、`MAE_mean` ± `MAE_sd`，`N` = 3|样本标准差，不标为置信区间。若图 01、02 已带误差棒，可合并展示|
|10 · 训练与验证损失|[loss.csv](plot_data/loss.csv)|按 `Model`、`Seed` 分组，横轴 `Epoch`，纵轴 `Train_Loss`、`Validation_Loss`，可用 `Learning_Rate` 注释|同图固定任务和种子，用线型分训练/验证。早停处结束，缺失轮次不补零|
|11 · 同窗预测曲线|[prediction_curves.csv](plot_data/prediction_curves.csv)|固定 `Seed`、`Sample_Index`、`Variable`，按 `Step` 升序，横轴 `Step` 或 `Date`，纵轴 `Ground_Truth`、`XLinear`、`R-XLinear`、`A-XLinear`、`RAF-XLinear`|真实值用黑实线，五条线共用同一批行。每窗单独画，禁止拼接|
|12 · 融合分布|[fusion_distribution.csv](plot_data/fusion_distribution.csv)|横轴 `Model`，纵轴 `Alpha`，按 `Seed` 分面画箱线图。可另画 `Alpha` 对 `Window_MSE` 散点|全测试集 157440 行。标清局部放大范围，参考线 α = 0.5，避免把种子差异当作样本变化|
|13 · 门控输出|[gates.csv](plot_data/gates.csv)|横轴 `Model`，按 `Seed` 配对。分面画 `Temporal_Sigmoid` 和 `Raw_Gated_Abs`、`Output_Abs`|依次为平均门值、残差相加前幅值、融合前实际幅值。`Output_SD` 是窗间波动，不能当三种子误差棒|

**图 11 的固定取样规则**　只用 `Seed=2025`、`Variable=OT`。下表为文件内真实窗号，起点为 0。版面只够一窗时，建议所有任务统一用首窗。PPT 可并排展示 Weather 两个跨度的首窗，图注注明“示例窗口”，总体结论取全测试集统计。

|任务|首窗|中间窗|末窗|每窗行数|
|---|---:|---:|---:|---:|
|ETTh1 · 96|0|1392|2783|96|
|ETTh1 · 192|0|1344|2687|192|
|Weather · 96|0|5216|10431|96|
|Weather · 192|0|5168|10335|192|

**结构图另画**　按 [模型绘图说明](../../improved/MODEL_DRAWING_GUIDE.md) 标出目标时间支直连、跨变量支、融合网络与预测头。残差只加在目标时间支。结构图依据源码绘制，无对应实验 CSV。

## 5. PPT 组建议页序

|页|页面要回答的问题|放什么内容|
|---|---|---|
|1|研究什么问题？|课题名、组员分工、带外生输入的单目标时间序列预测任务|
|2|改了哪里？|结构图标出 R 和 A 的插入位置，解释四个消融组合及 33 个参数的来源 `2×8+8+8×1+1`|
|3|比较是否公平？|48 组实验矩阵、三个种子、CPU、统一划分和验证选模。附检查点回放最大绝对差 0|
|4|哪些任务有效？|图 04、05 并排，四个任务都保留。直接标 Weather 96 的 +3.34% / +2.19% 和 Weather 192 的 −2.56% / −1.13%|
|5|收益主要来自哪个模块？|图 03 配图 09 或种子配对表。指出 R 贡献主要收益，A 单独使用变化很小，联合收益有限|
|6|成本增加多少？|图 06、08，标明参数 +33、CPU 平均延迟增加 5.61%～8.80%。图 07 可放备用页|
|7|模型内部发生了什么？|图 12、13，比较 Weather 两个跨度，区分门值、输出幅值与预测误差。图 11 可作同窗示例|
|8|结论适用到哪里？|三项均值改善、一项退化，只有三个种子。固定权重对照可作为后续研究，不能列为已做实验|
|备用页|回答数据追问|图 01、02 的完整均值与标准差、图 10 的损失曲线、图 11 的预选窗及 [原始计时](timing_trials.csv)|

## 6. 负面结果和结论措辞

|容易误写的结论|建议采用的表述|
|---|---|
|“所有场景都更准确”|Weather 192 的 RAF 在三个种子上两项误差均上升，平均 MSE 上升 2.5593%，MAE 上升 1.1262%。模型宽度、训练设置和跨度同时变化，退化原因尚未分离。|
|“融合模块显著提升精度”|A 单独启用时各项改善率绝对值都小于 0.05%，Weather 两项均值略差。在 R 上加入 A 后，三项均值进一步改善，Weather 192 略有退化。|
|“三项平均改善说明每次都更稳”|ETTh1 192 的 RAF 在 2025 种子上 MSE 高于基准。Weather 96 的 MAE 标准差从 0.00008316 增至 0.00041460。三种子结果只作描述性比较。|
|“α 代表特征重要性，幅值增大导致退化”|α 是分支缩放系数。各次跨窗标准差非零，但多数变化很小。未做固定 α 对照，权重和幅值与误差之间的相关性不能证明因果。|
|“只增加 33 个参数，所以速度不变”|统一测试使用 CPU 4 计算线程、1 互操作线程、eval、关闭梯度，每份权重预热 10 次、计时 50 次。RAF 实测更慢。历史 `Inference_Time` 或 `Test_forward_s` 是整套测试前向秒数，不能用于本次延迟比。|

**论文摘要或答辩结尾可用**

> 在 ETTh1 和 Weather 的 96、192 步预测中，RAF-XLinear 仅增加 33 个可训练参数，在四项任务中的三项降低了三种子平均 MSE 和 MAE。Weather 96 步的两项误差分别降低 3.34% 和 2.19%，而 Weather 192 步分别上升 2.56% 和 1.13%。消融结果显示，残差路径贡献了主要收益，自适应融合的额外收益因任务而异。统一 CPU 测试中，平均每批推理延迟增加 5.61%～8.80%。

## 7. 合稿前核对

- [ ] 论文组核对四项任务、16 个模型均值、样本标准差、改善率方向和小数精度。
- [ ] 绘图组核对图号、单位、图例、窗号、误差棒含义和负值，交付可编辑图及导出图片。
- [ ] PPT 组核对正文保留 Weather 192 退化与延迟增加，备用页能定位原始表格。
- [ ] 三人共同确认同一数字在正文、图注、PPT 和讲稿中仅有舍入差异，未把示例窗或单种子结果替代总体结果。
