# XLinear 环境检查

**结论：可以在 CPU 上开展 ETTh1 和 Weather 的 XLinear 复现实验。当前环境无法使用 GPU 加速。** 仅验证导入、数据加载和推理，未训练、反向传播或验证论文指标。

检查日期为 2026-12-17。项目根目录为 `D:\XLinear_321015`，论文位于 `paper\XLinear.pdf`。官方代码位于 `original\XLinear`，Git 提交为 `8398e656e945da84a79e8b2f64af8f3f68842e19`。

## 系统与解释器

| 项目 | 实测结果 |
| --- | --- |
| 系统 | Microsoft Windows 11 家庭版 中文版，10.0.26200 |
| CPU | AMD Ryzen 9 7945HX with Radeon Graphics，16 核 32 线程 |
| 物理内存 | 24 GiB（8 + 16 GiB） |
| 显卡 | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB |
| 驱动 | NVIDIA 617.71，nvidia-smi 显示 CUDA UMD 13.4 |
| 系统 Python | 3.13.11，`D:\python\python.exe`，pip 25.3 |
| 项目 Python | 3.11.18，`D:\XLinear_321015\.venv\Scripts\python.exe` |

系统 Python 未安装 torch，已有 NumPy 2.5.5、pandas 3.1.2、scikit-learn 1.10.0 与官方固定版本不同。PATH 中未发现 Conda，检查到的其他课程虚拟环境也使用 Python 3.13。官方未单列 Python 版本，考虑到 NumPy 1.26.4 和 pandas 2.1.3 的二进制包兼容性，使用项目内的 uv 安装独立 Python 3.11 和虚拟环境。请保留 `.python`，它是 `.venv` 的基础解释器目录。未修改系统 Python、驱动或其他项目环境。

## PowerShell 使用方法

```powershell
Set-Location D:\XLinear_321015
.\.venv\Scripts\Activate.ps1
python -B .\check_env.py
```

若 PowerShell 限制执行激活脚本，可在项目根目录直接运行 `.\.venv\Scripts\python.exe -B .\check_env.py`，无需修改执行策略。

## 依赖和 CUDA

项目 pip 26.3.1。清华 PyPI 镜像安装的 torch 2.6.0、NumPy 1.26.4、pandas 2.1.3、scikit-learn 1.6.1 满足官方固定版本，另有 Matplotlib 3.11.2 和 SciPy 1.17.1。六项均成功导入。`pip check` 通过，`requirements-reproduction.txt` 保存了清华源和 27 项包版本，已用 pip 模拟安装核对。源码未使用 tqdm 或 einops，均未安装。ptflops 仅在可选计算量统计中导入，未启用。

官方 CUDA 12.4 wheel 下载遇到超时，按用户选择停止下载，保留清华源提供的 Windows CPU 版。NVIDIA 驱动 API 初始化成功，版本值 13040，识别到 1 块设备。PATH 未找到 nvcc。PyTorch 实测 `torch.version.cuda=None`、`torch.cuda.is_available()=False`、设备数 0，因此跳过 GPU 运算。当前无法验证 CUDA 版 PyTorch 与驱动的实际运算兼容性。硬件适合优先使用 GPU，后续如需加速，需另行安装 CUDA 构建并重跑检查。未更新驱动。

## 实测结果

PowerShell 激活成功。CPU 张量创建、矩阵乘法数值校验和简单全连接网络前向均通过。已导入官方 `models.XLinear.Model` 和 `Exp_Main`。依据两个外生变量脚本首组 96 步输入、96 步预测配置，使用官方数据加载器读取测试集首批样本，检查时设 batch_size=2、num_workers=0，随机初始化模型并启用 eval 和 inference_mode。

| 数据 | 输入形状 | 输出形状 | 数值 |
| --- | --- | --- | --- |
| ETTh1 | (2, 96, 7) | (2, 96, 1) | 全部有限 |
| Weather | (2, 96, 21) | (2, 96, 1) | 全部有限 |

检查后官方仓库 `git status --short` 为空。未修改模型、脚本或原始数据。

## 数据与路径

官方 `script/forcast_exogenous/etth1_ms.sh` 和 `weather_ms.sh` 使用 `./dataset/`。从 `original\XLinear` 调用 `run_longExp.py` 时，需将该参数替换为 `--root_path ../../datasets/`。下表给出配套参数，两者均使用 `--features MS --target OT`。检查脚本按自身位置解析绝对路径。

| 文件 | 行 × 列（含 date） | 时间范围 | 配套参数 |
| --- | --- | --- | --- |
| ETTh1.csv | 17,420 × 8 | 2016-07-01 00:00 至 2018-06-26 19:00 | `--data ETTh1 --data_path ETTh1.csv --enc_in 7` |
| weather.csv | 52,696 × 22 | 2020-01-01 00:10 至 2021-01-01 00:00 | `--data custom --data_path weather.csv --enc_in 21` |

两个 CSV 均能读取，首列 date 可解析，最后一列 OT 为预测目标，其余数值列为外生变量。全表均无空值或无穷值。ETTh1 的 17,419 个间隔均为一小时，未发现重复时间戳或 -9999。

Weather 通常每 10 分钟采样。2020-05-12 06:00 出现两次，2020-05-29 09:30 到 11:10 之间缺少 9 个预期时间点。风速 wv、最大 PAR 和 OT 分别有 1、30、50 个 -9999，疑似缺测占位值。另有三个列名的单位含替换字符，按位置读取不受影响。官方加载器会把 -9999 作为数值参与标准化，可能影响指标。复现实验应记录所用文件和处理方式，本次保留原始行序和数值，未清洗或补齐。

### 原始 CSV 的 SHA-256

- ETTh1.csv 为 `F18DE3AD269CEF59BB07B5438D79BB3042D3BE49BDEECF01C1CD6D29695EE066`
- weather.csv 为 `34EE981D07313E51DA2A50BB600072C8AE4A69CB4B0651F4CB93A069D7A2BA63`
