# 自主 TF-C 预训练与 DNA-PPG 小规模实验

**结论**　先训练并验证独立教师，再冻结该教师训练学生。两个阶段均使用真实 VitalDB 波形，未使用 PPG-BP。当前权重适合流程测试。学生特征过于集中，尚不宜替代官方权重。本轮没有完成论文规模的 VitalDB + MESA 训练。

## 数据与隔离

从 [VitalDB 公开 API](https://vitaldb.net/dataset/?query=api) 选择 caseend 在 2400 至 4100 秒且四条轨道均存在的病例，按受试者去重并按病例编号取前 12 人。有选择偏差。清单在 data/raw/pilot.csv。500 Hz PLETH 按连续有限区间重采样至 125 Hz，0.5–12 Hz 四阶 Chebyshev II 双向带通，6 点双向平滑，每 10 秒切一个非重叠窗口。拒绝近常量和超过 95% 相邻差低于动态阈值的窗口，逐段 Z-score。按相同时间窗对正值 MBP、HR、SpO₂ 求均值，HR 和 SpO₂ 同时缺失则舍弃。未采集 DBP/SBP，两列保留 NaN。共 3909 段，三项有效数分别为 2182、3552、3899。

种子 42 从排序后的身份中打乱取前两人验证，其余 10 人训练。训练 3279 段，验证 630 段。训练每轮 51 批，验证固定 9 批共 576 段，尾数舍弃。特征诊断使用全部 630 段。验证集用于选模和校准方案比较，不是独立测试集。

## 自主教师

对照 [作者 TF-C 脚本](https://github.com/yyzyyz001/DNA-PPG/blob/ef11407214d0f8b2c61607f781a976d0e98426ea/baselines/TFC/training_tfc.py)。独立随机初始化，两个增强视图均用形态分支概率。频域输入为全长 FFT 模。损失为 0.2 × (时域 Poly-NT-Xent + 频域 Poly-NT-Xent) + 时频投影 Poly-NT-Xent，温度 0.2。原脚本计算的 loss_c 没有进入最终优化目标。损失及梯度与上游 FP64 对照通过。采用完整遍历的 epoch，Adam 学习率 0.0001，每批 64，20 轮 1020 次更新。已从第 1、5 轮检查点实际续训。按增强验证损失选择第 20 轮，额外仅以未增强训练片段刷新 BN 统计量，关闭 Dropout，不更新参数。这是针对推理输入的本地改动。

|状态|验证损失|原始波形时域检索同片段频域的 Top-1|
|---|---:|---:|
|随机初始化|12.5165|1.39%|
|第 5 轮|8.4025|1.56%|
|第 20 轮|8.2674|1.91%|
|校准后|7.8299|6.42%|

随机水平为 1/64。校准后正确 37/576，超过初始化和随机水平且验证损失下降，仅作工程接入检查，不代表已恢复原教师的邻域质量。验证文件包含数据和权重 SHA-256。训练入口核对教师身份后才运行。

## 双分支训练和风险

使用 official 公式和增强、从头初始化学生，冻结 calibrated.pt。配置覆盖为 10 轮、每批 64，Adam 峰值学习率 0.001、5% 预热后余弦衰减，生理分支前半程余弦升至 0.7。共 510 步。首末轮联合损失为 4.1451 与 4.0623，权重随训练变化，不能据此推断下游改善。导出的编码器逐键等于末轮学生编码器。

![训练与检索曲线](../outputs/dna_pilot/training.png)

同一留出集上，所有不同片段对的平均余弦相似度为学生 0.988、官方 0.449。特征去均值后将奇异值平方归一化为概率，以其熵的指数定义有效秩，分别为 3.21、11.23。学生仍有变化，但方向集中。官方模型可能见过这些 VitalDB 信号，该对比仅为诊断。扩大训练前建议增加受试者多样性、监控有效秩和下游验证，获取授权的 MESA 数据后另建大规模分片数据管线。

## 复跑

Windows 在工程根目录使用已安装的环境执行。以下训练命令用于新输出目录。已有训练需要加 --resume，从最近完整轮继续；学生总轮数和配置须保持不变。继续训练教师会改变权重，请将后续实验和本轮产物分开存放。当前读取整个试验集入内存。

```powershell
.venv/Scripts/python.exe -m scripts.vital_pilot
.venv/Scripts/python.exe -m scripts.prepare_vital
.venv/Scripts/python.exe -m scripts.train_teacher --epochs 20
.venv/Scripts/python.exe -m scripts.calibrate_teacher
.venv/Scripts/python.exe -m scripts.train_dna --epochs 10 --batch 64 --profile official
.venv/Scripts/python.exe -m scripts.audit_pilot
.venv/Scripts/python.exe -m pytest -q
```

outputs/teacher 中 best.pt 为原始教师，calibrated.pt 为接入学生的冻结教师。outputs/dna_pilot 中 encoder.pt 为学生编码器。各自的 last.pt 保留 Adam 和轮次，history.json 保存逐轮指标。原官方权重保持不变。
