# XLinear 外生变量预测 · CPU 复现与模型改进

本项目基于 [Zaiwen/XLinear](https://github.com/Zaiwen/XLinear) 开展复现和改进实验。[原始代码](original/XLinear/) 保留了上游的 [MIT 许可证](original/XLinear/LICENSE)。

- [改进模型](improved/models/) · [改进设计](improved/IMPROVEMENT_DESIGN.md) · [代码变更](improved/CODE_CHANGES.md)
- [最终实验报告](results/analysis/FINAL_EXPERIMENT_REPORT.md) · [对比结果](results/analysis/comparison_summary.csv) · [消融实验](results/analysis/ablation_summary.csv)

仓库提供实验配置、指标和汇总表。运行下方命令前，请参考[环境说明](ENVIRONMENT.md) 准备 Python 环境及 ETTh1、Weather 数据集。模型权重和完整预测数组需通过训练生成。

使用项目现有的 Windows x64 环境。保留 .python、.venv、datasets 和 original/XLinear 的相对位置。无需激活环境或安装 CUDA。训练入口直接导入本地官方代码，在项目根目录运行，默认每进程 4 个计算线程。

## 查看本次结果

- [复现报告](reproduction/REPRODUCTION_REPORT.md) · [论文核对](reproduction/PAPER_ANALYSIS.md) · [模型绘图说明](reproduction/MODEL_DESCRIPTION.md)
- [逐次结果](results/reproduction/reproduction_summary.csv) · [论文对比](results/reproduction/paper_comparison.csv) · [三种子统计](results/reproduction/seed_statistics.csv) · [数据使用指南](results/reproduction/RESULTS_GUIDE.md)

只复核现有结果并重建汇总表，执行以下 PowerShell 命令。该步骤不重新训练或推理。

```powershell
.\.venv\Scripts\python.exe -B .\reproduction\summarize.py
```

## 独立重跑

以下命令使用新目录，避免覆盖本次结果。重复执行前换一个未使用的输出目录。可按需只传一个实验编号。01、02 分别是 ETTh1 和 Weather 的 96 步，03、04 是相同顺序的 192 步。输入均为 96，目标为 OT。smoke 只跑一轮，独立于正式统计。

```powershell
Set-Location D:\XLinear_321015
$out = ".\results\repeat"
.\.venv\Scripts\python.exe -B .\reproduction\run.py smoke --out $out
foreach ($seed in 2025,2026,2027) {
    .\.venv\Scripts\python.exe -B .\reproduction\run.py EXP-01 EXP-02 EXP-03 EXP-04 --seed $seed --out $out
}
.\.venv\Scripts\python.exe -B .\reproduction\summarize.py --out $out
```

默认输出为 results/reproduction，已有同名目录会拒绝覆盖。汇总脚本识别上述三个种子。遇到失败先查相应 run.log，保留故障目录后在新的输出目录重跑。环境与原始数据校验值见 [ENVIRONMENT.md](ENVIRONMENT.md)。

## RAF-XLinear 改进实验

[设计](improved/IMPROVEMENT_DESIGN.md) · [绘图](improved/MODEL_DRAWING_GUIDE.md) · [代码差异](improved/CODE_CHANGES.md) · [实验报告](improved/IMPROVEMENT_REPORT.md) · [数据指南](improved/RESULTS_GUIDE.md) · [六组初步结果](results/improved/pilot/pilot_summary.csv)

在 PowerShell 项目根目录执行。第一行激活已有环境，也可以直接使用第二行指定的解释器。以下检查不启动正式训练。

```powershell
. .\.venv\Scripts\activate.ps1
$py = ".\.venv\Scripts\python.exe"
& $py -B improved/test_improved_model.py
& $py -B improved/summarize.py
Import-Csv results/improved/pilot/pilot_summary.csv | Format-Table ID,Model,Dataset,Status,Best_Validation,MSE,MAE
```

### 单独运行

下列命令各自启动一次训练，默认 ETTh1、96→96、种子 2025、4 线程。按需选一条。加 --check 可只构建模型。第一条走双关闭兼容路径，未改动的官方复现入口见上文。已有基准和 pilot 无须重跑。

```powershell
& $py -B improved/run.py --out results/improved/runs
& $py -B improved/run.py --rg --out results/improved/runs
& $py -B improved/run.py --aff --out results/improved/runs
& $py -B improved/run.py --rg --aff --out results/improved/runs
& $py -B improved/run.py --rg --aff --dataset Weather --seq-len 96 --pred-len 192 --seed 2027 --threads 4 --out results/improved/formal --check
```

脚本按模型、数据、输入长度、预测长度、种子建立子目录，拒绝覆盖。--pilot 1 至 --pilot 6 是固定编号模式，覆盖数据、长度、模型、种子及输出位置，仅供首次生成 pilot。保留默认 4 线程。常规运行请省略 --pilot。非 96 输入属于额外实验，不能直接使用现成基准比较。

### 后续正式消融

固定当前实现后，复用已有 12 组 XLinear 和 6 组 pilot（若接受探索性运行纳入正式统计），下列循环补齐 30 组。若要求独立重跑全部 36 组改进模型，删除 continue 所在行并使用全新输出目录。本阶段仅验证配置，未运行正式循环。

```powershell
foreach ($ds in 'ETTh1','Weather') {
    foreach ($h in 96,192) {
        foreach ($seed in 2025,2026,2027) {
            if ($seed -eq 2025 -and $h -eq 96) { continue }
            $common = @('--dataset',$ds,'--pred-len',$h,'--seq-len',96,'--seed',$seed,'--threads',4,'--out','results/improved/formal')
            & $py -B improved/run.py @common --rg
            & $py -B improved/run.py @common --aff
            & $py -B improved/run.py @common --rg --aff
        }
    }
}
```

按同一数据、预测长度和种子配对比较，报告各任务三种子的均值、样本标准差及逐种子差异。improved/summarize.py 仅核验本次 pilot。
