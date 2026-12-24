# AuroraBP 到手环的直接迁移

本实验将官方 DNA-PPG 用作冻结特征提取器。Ridge 只接触公开源域的监督信息，手环仅用于已锁定的外部验证。第九阶段长训与该实验独立。外部评估中，两项目标的等权 MAE 点估计均高于源域均值基线。收缩压的配对差值区间整体大于零，舒张压区间跨零。具体结果及含实测点的图仅保存在本地。

## 复跑

从仓库根目录使用项目虚拟环境。下列 PowerShell 命令假设已将本机已授权试配目录和 AuroraBP 分折根目录分别指定为 `$batch` 与 `$src`。前者需含 samples.csv、reading_audit.csv、summary.json 和所引用的 JSON，后者需含 fold_assignments.csv 及 fold_1 到 fold_10。使用新目录以保留历次结果。

```powershell
$env:PYTHONPATH="src;."
$root="outputs/transfer_" + (Get-Date -Format "yyyyMMdd_HHmmss")
.venv/Scripts/python -m scripts.transfer_split $batch $root
.venv/Scripts/python -m scripts.transfer_source $src $root
.venv/Scripts/python -m scripts.transfer_eval $root
.venv/Scripts/python -m scripts.transfer_report $root --folder final
```

每条命令成功后继续。阶段目录已存在时拒绝覆盖。报告入口为 `$root/final/index.html`，图像已内嵌。另存的 PNG、个人清单、预测、特征和模型参数均在 Git 忽略目录中。重绘时可指定新的报告子目录。核对数据时可用 `scripts.transfer_split.verify` 检查各阶段的 lock.json。

## 设计与验收

1. `split` 保存受试者、纳排清单与合格区间，复核 JSON、ABPM 行号、标签、通道和波形。默认使用已审试配清单，未审读数只记数量。中心时差上限 300 秒。排除仅有 5 秒的记录及完全重复的波形组。按身份排序后用种子 42 打乱，测试和验证各留出约 15%。中央 5 秒检查精确重复。试配时间、袖带影响及方向仍待确认。
2. `source` 核对原始十折清单。每个身份读取唯一测试副本，再按清单重建每折角色。源域为最佳 5 秒、50 Hz，手环主方案从合格 10 秒取中央 5 秒并降至 50 Hz。保留各自上游处理，重采样至 125 Hz，逐段 Z-score 并两侧补零至 1,250 点。区别于论文统述的带通流程与官方预处理中的标准化次序。完整 10 秒对照直接从 100 Hz 重采样。只输入波形，特征为官方 Dense 512 维。
3. 每折训练集拟合标准化器和 Ridge，验证集以按人等权 MAE 对 SBP、DBP 分别选择 1 到 10⁶ 的七档十倍网格。保存折外预测和验证网格。heads.npz 中的 mean、scale、coef、bias、alpha 和 baseline 按折号排列，输出列为 SBP、DBP。使用 `scripts.transfer_source.predict` 对每折标准化及预测，外部取十折预测均值。不得用目标测试误差选择最佳折。
4. `eval` 检查输入与权重摘要，比较 Ridge 和相同训练折的标签均值。按人配对重采样 10,000 次，报告两侧百分位区间。完整 10 秒和时间差分组只作敏感性分析。测试组已用于首次评估。后续调参仅使用目标训练和验证组，若参照测试结果改变方法，独立确认需要新的留出数据。
5. 对照 `eval/metrics.csv`、`eval/bands.csv`、`eval/folds.csv` 和报告。图中的重复测量一致性界限仅作描述。特征偏移是事后统计，无法单独识别设备、人群、滤波或标签配对的因果作用。

回归测试覆盖划分顺序、重复组、时间边界、摘要篡改、输入形状、归一化、训练集隔离、折外标签扰动、按人权重和配对差值。运行 `.venv/Scripts/python -m pytest -q`。
