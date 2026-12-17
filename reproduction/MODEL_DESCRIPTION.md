# XLinear 外生输入分支绘图说明

对应 [PDF 第 3 页图 2](../paper/XLinear.pdf) 和 [models/XLinear.py](../original/XLinear/models/XLinear.py)。B 表示批量，L=96，C 包含目标列（7 或 21），D 为 d_model，H 为 96 或 192。符号按代码中张量实际顺序排列。

|阶段|运算|输出|
|---|---|---|
|历史输入|训练集标准化后的全部通道|B × L × C|
|窗口归一化|沿 L 求各自均值和标准差，转置|B × C × L|
|projection|每个通道共享 Linear(L,D) 和 Dropout|B × C × D|
|拆分|末行目标 U，其余外生 E|B × 1 × D 和 B × (C−1) × D|
|时间门控 temproal|把 U 与全局令牌 G 按末轴拼接，门控后等分|B × 1 × 2D → 两个 B × 1 × D|
|跨变量门控 cross|E 后追加更新令牌，交换后两轴，按 C 做门控|B × D × C|
|提取|仅保留最后一个通道，再转置|B × 1 × D|
|融合与 head|与时间分支拼接，Dropout，Linear(2D,H)|B × 1 × 2D → B × 1 × H|
|输出|转置，恢复 OT 窗口尺度|B × H × 1|

图中从时间门控分出两条线。目标特征直达拼接点，令牌经过跨变量门控后到达同一拼接点。外生历史只接入第二个门控。没有未来外生值、循环解码或注意力矩阵。以 EXP-02 为例，时间门的宽度变化为 2048 → 256 → 2048，跨变量门为 21 → 21 → 21，预测头为 2048 → 96。

## 公式与代码

Model.forward 在 MS 下进入 Model.forcast_exogenous。窗口均值 $\mu$ 停止梯度，标准差 $s=\sqrt{\mathrm{Var}_{L}(X)+10^{-5}}$ 使用总体方差。投影输入为 $(X-\mu)/s$ 的转置。Forcast_with_exogenous.forward 拆分投影结果，并把全 1 初始化、可学习的 global_token 从 $1\times1\times D$ 复制到每个样本。

Gating_Block.forward 沿末轴计算。两组门的参数独立，Linear 均含偏置。对应式 (4)、(6)，下式显式写出代码里的 Dropout，本轮两个门内部丢弃率均为零。

$$
\mathcal G_k(z)=z\odot\sigma\left(W_{k2}\,\mathrm{Dropout}(\mathrm{ReLU}(W_{k1}z+b_{k1}))+b_{k2}\right).
$$

1. 时间门控在历史投影空间中进行，$[U',G']=\mathcal G_t([U,G]_D)$。两层宽度为 $2D\to t_{ff}\to 2D$。令牌的门值依赖目标历史，不能把 D 个特征直接标成 L 个原始时间点。
2. 跨变量门控令 $Z=\mathrm{transpose}_{1,2}([E,G']_C)$，$V=\mathcal G_c(Z)$。每个特征位置共享 $C\to c_{ff}\to C$ 网络。取 $G''=\mathrm{transpose}_{1,2}(V[:,:,-1:])$。外生值影响最后一个门值，输出令牌是该门值与原令牌的逐元素乘积。
3. 式 (7) 的预测为 $\hat Y=\mathrm{transpose}_{1,2}(\mathrm{Linear}(\mathrm{Dropout}([U',G'']_D)))\,s_{OT}+\mu_{OT}$。预测头同时产生 H 步。这里还原的只是窗口尺度。要恢复 CSV 单位，还需用训练集 OT 的标准差和均值逆变换。

## 局限及后续问题

**作者讨论**（第 6、9 页）涉及多变量预测中高维 VGM 的噪声筛选和扩展性，另提出优化回看长度和提升部署可靠性。本次最多只有 21 个通道，不能外推到数百变量场景。

**待验证假设**包括连续乘性门控可能衰减有用信号，以及拼接后的线性头可能难以按样本改变两路特征的相对贡献。后续可分别验证残差门控、自适应融合及两者联合的效果。固定数据划分、种子、训练预算、验证准则，记录误差和新增参数成本。上述设想均未在本轮实现或验证。
