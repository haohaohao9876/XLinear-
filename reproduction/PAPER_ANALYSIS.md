# XLinear 论文与源码核对

Chen、Jin、Huang、Feng，*XLinear: A Lightweight and Accurate MLP-Based Model for Long-Term Time Series Forecasting with Exogenous Inputs*，AAAI 2026。会议与 DOI 10.1609/aaai.v40i24.39121 见[官方 README](../original/XLinear/README.md)。页码按[本地 PDF](../paper/XLinear.pdf)从 1 起计。源码基准为 original/XLinear 的 8398e656e945da84a79e8b2f64af8f3f68842e19。

## 任务与证据

第 2 页式 (1) 仅使用截至当前的内生、外生历史预测未来。这里选表 2 的 MS 任务，最后一列 OT 是唯一预测目标。第 7 页表 4 是多变量输出，不能用来对比。第 3 页图 2、式 (2)–(7) 给出共享嵌入、全局令牌、时间门控 TGM、跨变量门控 VGM 和预测头。TGM 在目标嵌入和令牌的拼接向量上算门值，更新后的令牌与外生嵌入共同进入 VGM。VGM 中外生变量通过影响门值来调制令牌。保留的目标时间特征与新令牌拼接后一次线性映射到全预测区间。详见[绘图说明](MODEL_DESCRIPTION.md)。

第 4 页式 (8) 用均方误差训练。按第 5 页表 2，以下为 XLinear 列原值，每格按 MSE / MAE 排列，均为回看 96。保留额外两列便于核对，未将其列入本轮训练。

|数据|96|192|336|720|
|---|---|---|---|---|
|ETTh1|0.055 / 0.178|0.071 / 0.202|0.084 / 0.226|0.083 / 0.227|
|Weather|0.001 / 0.026|0.001 / 0.029|0.002 / 0.030|0.002 / 0.034|

## 数据和边界

第 5 页表 1 给出规模和频率。下列边界取自 data_provider/data_loader.py，按 CSV 去表头后的行号，左闭右开。

|数据与类|原始规模|训练|验证目标|测试目标|
|---|---|---|---|---|
|ETTh1 · Dataset_ETT_hour|17420 × 7，每小时|[0,8640)|[8640,11520)|[11520,14400)|
|Weather · Dataset_Custom|52696 × 21，通常每 10 分钟|[0,36887)|[36887,42157)|[42157,52696)|

ETTh1 按每月 30 天计 12/4/4 个月，末尾 3020 行未用。Weather 训练、测试分别取总长乘 0.7、0.2 后向下取整，其余归验证。自定义加载器把 OT 移至末列。两者都去掉 date，按通道只在训练段拟合 StandardScaler，再转换全表。Weather 原始重复时间、缺口、-9999 全保留，详情见 [ENVIRONMENT.md](../ENVIRONMENT.md)。不根据测试结果清洗或挑选样本。

验证和测试向前借 96 行历史，预测区间不跨边界。步幅 1，标签窗口含 48 行已知值和 H 行未来值，仅最后 H 行 OT 进入损失。data_factory.data_provider 对训练和验证打乱，对测试顺序读取，三者均 drop_last=True。因此验证每轮可能舍弃不同尾样本。测试窗口数按 floor((测试长度−H+1)/batch)×batch 计算。模型另按每个输入窗口做通道归一化并在输出还原该层，保存值仍为训练集标准化尺度。

## 脚本优先的参数

第 4 页给出种子 2025、Adam、通常 30 轮、早停、学习率及批量候选范围。具体取 script/forcast_exogenous 下 etth1_ms.sh 和 weather_ms.sh 的前两条命令，缺省值来自 run_longExp.py。四组均为 lr=0.0001，t_dropout=c_dropout=0，usenorm=1，itr=1，embed=timeF，freq=h。时间标记不传入模型，Weather 按行预测。

|ID|数据/H|d_model|t_ff|c_ff|嵌入/头 dropout|批量|轮数上限|耐心|
|---|---|---:|---:|---:|---|---:|---:|---:|
|01|ETTh1/96|512|128|7|0 / 0.2|32|30|5|
|02|Weather/96|1024|256|21|0.1 / 0|32|20|3|
|03|ETTh1/192|512|512|7|0.1 / 0.7|16|30|100|
|04|Weather/192|128|128|21|0.1 / 0|32|30|3|

03 未传 patience，默认 100，故 30 轮内不会提前停，仍回载最佳权重。论文描述前 3 轮恒定，随后衰减。官方 exp/exp_main.py 构造 OneCycleLR 时会先重置学习率，type3 分支不逐批推进它。实测第 1 轮 0.000004，第 2–4 轮 0.0001，之后每轮乘 0.9。复现保留此细节，逐轮记录更新前的实际学习率。

## 从命令到结果

1. run_longExp.py 设定 Python、NumPy、PyTorch 种子。exp/exp_basic.py 选择设备，Exp_Main._build_model 实例化 models/XLinear.py 的 Model。MS 走 forcast_exogenous，M 走 forcast_multi。
2. Exp_Main._get_data 调用官方工厂。train 中 Adam 清梯度、前向、MSELoss、反传和更新。vali 用 eval 和 no_grad 求批均值。utils/tools.py 的 EarlyStopping 在验证损失下降或持平时覆盖 checkpoint.pth，连续变差达到耐心值时停止。
3. 官方每轮还计算测试损失。复现将测试加载和评估推迟到最佳权重回载后，去掉此轮内访问也会改变后续随机数消耗。官方 test 按批拼接后调用 utils/metrics.py，追加 result.txt、保存 pred.npy 和示例图，真值保存默认注释。复现直接调用同文件的 MSE、MAE，分别对所有窗口与步长的平方误差、绝对误差取平均，同时保留预测与真值。具体变更见[报告](REPRODUCTION_REPORT.md)。
