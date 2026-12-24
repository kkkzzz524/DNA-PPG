# 手环信号核查与冻结回归适配

本次使用[首次直接迁移](transfer.md)的划分、官方编码器和中央 5 秒输入。保留同一测试集便于配对，首次的结果已知，本轮属于同组后续比较。所有含个人信号、标签、分组、预测、参数及实测图的材料均保留在本机。

## 复跑顺序

在仓库根目录使用项目虚拟环境。沿用首次运行的 `$root`、`$src` 与 `$batch`。另设 `$raw` 为本地已授权的设备原始目录。需保留批次中引用的原始路径，以及与批处理同级的可信本地 VitalPy 运行时。审计复用其中的 BaselineRemoval.py 源文件，调用使用当前虚拟环境内的 SciPy。没有重新解码 BIN。

```powershell
$env:PYTHONPATH="src;."
$out="outputs/adapt_"+(Get-Date -Format "yyyyMMdd_HHmmss")
.venv/Scripts/python -m scripts.adapt_morph $src $root $out
.venv/Scripts/python -m scripts.adapt_audit $batch $raw $root $out
.venv/Scripts/python -m scripts.adapt_fit $root $out
.venv/Scripts/python -m scripts.adapt_eval $root $out
.venv/Scripts/python -m scripts.adapt_report $out --folder final
```

逐步检查成功状态。阶段输出目录不可覆盖，各阶段通过 lock.json 追踪文件完整性。首次训练与外部验证脚本保持原版本。报告为本轮分析模板，关键比较方向变化时会提示复查解读。数值结果另存为 eval/metrics.csv。运行 `.venv/Scripts/python -m pytest -q` 检查窗口、回归隔离和统计代码。

## 实验解释

1. 训练组与源域在相同 5 秒、50 Hz 口径比较偏度、上下斜率及频谱。导出程序反转后再恢复设备方向。检查带通、基线校正、原表时间与数值、首选候选、索引和逐窗波形摘要。数值回放通过，ABPM 记录时刻与袖带操作的关系仍需外部依据。
2. 不改变原方向的主实验仅改为使用目标训练组估计标准化参数与 Ridge 系数。沿用上一轮七档网格，两个血压指标分别按验证组个人等权 MAE 选择，验证不并入训练。取反、追加带通及二者组合只作验证组诊断，未用于测试选优。fit/head.npz 中的 mean、scale、coef 和 bias 与 transfer_source.predict 兼容，baseline 为训练标签均值，offset 为训练残差均值。
3. 测试先校验受试者、时差、标签和旧模型回放，再使用存档的直接迁移预测。对照包含训练均值和训练残差偏置校正。每人先算 MAE，以受试者为单位配对重采样。额外提供按个人均值的误差与去个人均值的描述性误差，后者不可作为部署预测。
4. 重训相对直接迁移改善，未确认优于目标训练均值。源域模型在手环验证组取反后误差降低。原始方向、分布偏移和配对时差均需后续研究，尚无法独立确定贡献。测试集已使用，保留本次结果，新方案独立验证需新的留出人群。
