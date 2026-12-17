# 代码交接

仅修改根目录 README.md，追加运行说明。新增文件如下。官方源码、复现代码和既有结果均作为只读输入。项目根目录没有 Git 元数据，用文件哈希核查。

|新增路径|职责|
|---|---|
|improved/models/RAF_XLinear.py|Model 继承官方 Model，沿用原始归一化、预测头和输出；Backbone 接管 MS 数据流；AdaptiveFusion 生成 α|
|improved/run.py|config 从已有 EXP-01…04 的 config.json 恢复配置；Experiment 覆写模型构造；run 训练和评估；diagnostics 在计时外采样；execute 管理独立目录及日志|
|improved/test_improved_model.py|check 用真实批次和四份原模型 checkpoint 检查前后向及计时|
|improved/summarize.py|row 逐项检查配置、标签、预测、历史、权重并重算指标，写汇总|
|improved/check_weather.py|仅针对本轮 Weather 96 步种子 2025 的抽样诊断，利用 PILOT-04 第 4 轮最佳权重重放第 5 轮首批。记录 results/improved/weather_batches.csv，不执行优化|
|improved/ 下五份 Markdown|设计、绘图、代码差异、结果指南和本次报告|
|results/improved/|before.csv 及完整性核查记录、tests.csv、pilot/ 下六组产物与汇总|

## 开关与差异

入口 --rg 对应 use_residual_gating，--aff 对应 use_adaptive_fusion，缺省皆 False。顺序为 RG、AFF 时，00 对应 XLinear，10 对应 R-XLinear，01 对应 A-XLinear，11 对应 RAF-XLinear。命令见[项目首页](../README.md)。

原版 Forcast_with_exogenous.forward 在 temproal 之后切片。新版 Backbone.forward 用 chunk 等分，RG 在第一半加 en。cross 后取末列并转置，AFF 开启时把原先直接 cat 的两个输入交给 AdaptiveFusion.forward。保留官方模块名、注册顺序与权重键，AFF 独有 backbone.fusion.net.*。在 CPU fork_rng 内初始化 AFF，避免额外初始化消耗后续抽样与 Dropout 的随机数。每次训练重新设种子，不将基准最优权重用于改进模型训练。

reproduction/run.py 将模型构造、目录和训练绑定在一个函数里。因此新入口沿用其训练循环，直接复用 Exp_Main 的数据、验证、优化器与损失函数，以及原早停、学习率、指标、内存和 JSON 工具。新增每轮首批梯度范数、末批验证 α、最佳验证损失和测试诊断。未修改原入口。模型文件依赖原项目顶层 models 包，由运行入口设置搜索路径。建议从项目根目录导入 improved.run。
