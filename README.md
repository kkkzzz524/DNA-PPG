# DNA-PPG 复现工程

第一阶段提供独立 Python 包、参数校验、上游源码快照和 GPU 自检。第二阶段已完成 [ResNet-1D 权重加载与逐层验证](docs/resnet.md)。

## 在 Windows PowerShell 中重建

在本目录执行，需要 Git、uv 和兼容 CUDA 12.1 的 NVIDIA 驱动。

```powershell
uv sync --locked --no-editable
./scripts/restore.ps1
uv run --locked --no-editable python scripts/verify.py
uv run --locked --no-editable pytest -q
uv run --locked --no-editable ruff check src tests scripts
uv run --locked --no-editable mypy
```

已安装环境可直接运行 `.venv/Scripts/python.exe scripts/verify.py`。自检需要 GPU，配置测试仅需 CPU。
锁文件固定项目依赖，reference.json 固定上游提交与权重摘要。摘要用于检测后续文件变化，未由作者签名。
上游目录只用于比对，不加入包搜索路径。脚本不会覆盖已有的不同权重。

[源码审查记录](docs/audit.md)列出实验差异。configs 中两份配置仅覆盖首批已核对的训练参数。
数据放在 data/，模型放在 checkpoints/，运行结果写入 outputs/，这些目录均不纳入版本控制。
依赖范围覆盖重构工程第一阶段，原仓库脚本的额外依赖按后续模块引入。



## 第三阶段

[PPG-BP 实验报告、结果和复跑命令](docs/ppgbp.md)

[PPG-BP 多种子、特征层及嵌套交叉验证补充实验](docs/sensitivity.md)

## 第四阶段

[双邻域对齐算法、配置差异与数值验证](docs/alignment.md)

## 第五阶段试验

[自主 TF-C 训练、教师校准与小规模 DNA-PPG 预训练](docs/teacher.md)

## 5B

[十万段预训练实验与下游对照](docs/5b.md) · [实验协议与复跑方法](docs/5b_protocol.md)

[5B 表 4 五组消融实验](docs/ablation.md) · [消融复跑协议](docs/ablation_protocol.md)

## 版本记录

每个实验阶段单独提交，记录方法、复跑入口和验证结果。数据、受试者级预测、模型权重、虚拟环境及上游仓库均保留在本地。文档中指向 outputs/ 的路径需要本地复跑生成。

- 基线至 5B-A · [血氧尺度回退](docs/spo_fallback.md) 和 [阶段报告](docs/DNA-PPG-report.html)。已完成五组消融及三组血氧尺度回退实验，39 项测试通过。原版 Full 继续作为主基线。

### 5B-B · 全零行稳定归一化

- 复现分支为 [reproduction](https://github.com/kkkzzz524/DNA-PPG/tree/reproduction)，main 保留上游源码。下列实验均在项目根目录运行，PowerShell 先执行 `$env:PYTHONPATH="src"` 使用当前提交。
- `.venv/Scripts/python -m scripts.phys_variants stable all` 依次核验、训练和评价。仅全零行用 FP64 重算距离并排除对角线后做 softmax。保留官方缺失值规则。
- 实测 805,120 行中 57,200 个全零行全部恢复，其余 747,920 行逐元素一致，仍有 912 行质量不超过 0.999。41 项测试通过。

[5B-B 图表](docs/results/stable/effects.png) · [配对区间](docs/results/stable/contrasts.csv) · [指标](docs/results/stable/summary.csv) · [表征](docs/results/stable/geometry.csv)

三组各 6,290 步，PPG-BP 219 人，三轮嵌套验证。下表为平均绝对误差，血压单位 mmHg，心率单位 bpm。

|模型|有效秩|收缩压|舒张压|心率|
|---|---:|---:|---:|---:|
|S3|2.37|16.95|8.90|4.69|
|S4|13.73|15.64|8.67|4.58|
|Full|12.12|14.94|8.84|4.48|

Full 收缩压相对原版下降 0.22，配对 95% 区间为 [−0.84, 0.40]。九项区间均含零，单预训练种子不足以证明稳定收益。

### 5B-C · 生理指标自适应加权

运行 `.venv/Scripts/python -m scripts.phys_variants adaptive all`。按批内有效观测计算每维 min(1, (1.4826 × MAD)² / 总体方差)，零变异或整列缺失时权重为零。跨维归一化后计算距离，排除自身并做稳定 softmax。三维均不可靠时对其他样本均匀分配。该变体也改变了归一化，效果不能单独归因于加权。43 项测试通过。

[5B-C 图表](docs/results/adaptive/effects.png) · [配对区间](docs/results/adaptive/contrasts.csv) · [指标](docs/results/adaptive/summary.csv) · [表征](docs/results/adaptive/geometry.csv)

|模型|有效秩|收缩压|舒张压|心率|
|---|---:|---:|---:|---:|
|S3|1.99|16.68|8.74|4.69|
|S4|13.16|15.60|9.10|4.32|
|Full|10.69|15.76|8.76|4.45|

沿用 5B-B 的训练预算和评价协议。805,120 个目标行均通过归一化检查。S3 两项血压 MAE 相对原版下降 0.399 和 0.239 mmHg，但有效秩由 3.02 降至 1.99。Full 收缩压反升 0.60，95% 区间跨零。单种子且未校正多重比较，后续扩容保留官方损失。

### 5C · VitalDB 扩容

暂缺授权 MESA 数据，本轮目标为约 20 万段 VitalDB。沿用已构建的 5B 和原病例筛选条件，追加新受试者，固定原 19 人留出集。新增病例缓存复用 data/5b 下的独立病例文件，不改原合并数据。先执行 `.venv/Scripts/python -m scripts.build_5b --expand`，再执行 `.venv/Scripts/python -m scripts.expand_vital all`。后者先核验 5B 前缀、留出身份、窗口间隔及哈希，然后重训 4 轮 TF-C、校准并校验教师、训练 10 轮官方配置学生，最后复用相同下游折。输出位于 outputs/5c，支持轮末续跑。单元测试共 44 项。

- [数据核验](docs/results/5c/cohort.json) · [教师训练](docs/results/5c/tfc.json) · [留出验证](docs/results/5c/validation.json)。共 195 人、200,673 段，176 人 180,830 段训练，19 人 19,843 段留出。TF-C 更新 5,648 步，128 选 1 命中率由校准前 25.15% 升至 66.55%。该指标只衡量跨域检索。

- [学生日志](docs/results/5c/dna.json) · [表征](docs/results/5c/geometry.csv) · [下游评价](docs/results/5c/summary.csv) · [配对区间](docs/results/5c/contrasts.csv)。完成 14,120 次更新，运行 `.venv/Scripts/python -m scripts.plot_expansion` 出图。

![5C 对照](docs/results/5c/comparison.png)

同一批 2,048 段上有效秩 10.52 → 16.37，平均余弦 0.688 → 0.612。5C 收缩压、舒张压、心率 MAE 为 15.52、8.86、4.70，较 5B 分别变化 +0.35、−0.10、+0.38，三项配对区间均含零。扩容也增加了训练步数，单次实验无法分离两者贡献。

### 第六阶段 · 腕带数据迁移

按需下载 [WESAD（Schmidt 等，2018）](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html)、[PPG-DaLiA（Reiss 等）](https://ubi29.informatik.uni-siegen.de/usi/data_ppgdalia.html) 和 [ECSMP（Gao 等，版本 2）](https://data.mendeley.com/datasets/vn5nknh3mn/2)。仅供获准的科研用途，引用时保留数据来源。只提交代码及汇总。依赖 reference.json 指定版本的上游标签文件和各阶段已训练的权重。仅从上述发布方获取数据，勿加载未知来源的 pickle。

```powershell
$env:PYTHONPATH="src"
foreach ($name in "wesad","ecsmp","dalia") {
    .venv/Scripts/python -m scripts.fetch_wrist $name
    if ($LASTEXITCODE -ne 0) { throw "Download failed" }
    .venv/Scripts/python -m scripts.wrist_eval $name
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
}
```

ZIP 按需分块，核验成员大小与 CRC。64 Hz 腕带信号标准化、0.5–12 Hz 滤波、重采样至 125 Hz。按受试者三轮五折划分，种子 42–44。分类使用训练折阈值与标准化、固定 C=1 的逻辑回归，逐轮合并折外概率计算 AUROC。回归使用内层四折选择 Ridge 系数。该协议与论文留出划分有差异。48 项测试通过。

- [WESAD](docs/results/stage6/wesad.csv) 共 15 人 657 窗，按人和情绪时段聚合为 75 条，再按训练折 30%/70% 分位数取两任务均保留的记录。三轮分别保留 68、64、64 条。5C 效价和唤醒度 AUROC 为 0.511 和 0.401，官方权重为 0.607 和 0.487。随机模型唤醒度达 0.630，应谨慎解读小样本结果。
- [SDB](https://doi.org/10.6084/m9.figshare.1209662) 访问返回 403，[VitalVideos](https://vitalvideos.org/) 暂无授权数据，两者均未计入。

- [ECSMP](docs/results/stage6/ecsmp.csv) 的 E4 目录实际含 67 人。1 人缺少 TMD 标签，1 人首尾各去 10 分钟后不足一小时，最终使用 65 人 827 段。按人平均特征，使用外层训练集中位数二分 TMD。5C AUROC 0.366 ± 0.045，5B 为 0.390 ± 0.051，官方权重为 0.526 ± 0.017。样本数与论文表中人数不同，保留原预测方向，未依据测试结果翻转标签。
- 运行 `.venv/Scripts/python -m scripts.plot_wrist` 绘制各轮均值与样本标准差。

![腕带迁移表现](docs/results/stage6/wrist.png)

### 2026-12-14 · 暂停记录

5B-B、5B-C、5C VitalDB 子集及 PPG-BP、WESAD、ECSMP 评价已完成。按要求停止全部本次实验与下载进程，不自动续跑。MESA、VitalVideos 尚无授权副本，SDB 下载返回 403。

PPG-DaLiA 本地缓存 671 块（1,396,964,607 字节），15 人中 12 人已完成 ZIP 成员 CRC 校验，S7、S8、S9 尚未完成。未运行完整 DaLiA 评价。恢复时保留 data/raw/stage6/dalia/chunks，在项目根目录依次执行以下命令，下载成功后再评价。图表生成后更新汇总与本文件，提交至 reproduction 分支。

```powershell
$env:PYTHONPATH="src"
.venv/Scripts/python -m scripts.fetch_wrist dalia
if ($LASTEXITCODE -ne 0) { throw "Download incomplete" }
.venv/Scripts/python -m scripts.wrist_eval dalia
if ($LASTEXITCODE -ne 0) { throw "Evaluation incomplete" }
.venv/Scripts/python -m scripts.plot_wrist
```

### 2026-12-15 · 开源数据下载优先级

腕带下载器按清华 TUNA、阿里云、原发布者的顺序检查已配置的 HTTPS 归档地址。环境变量为 `DNA_PPG_<数据集大写>_TUNA` 与 `DNA_PPG_<数据集大写>_ALIYUN`，例如 `DNA_PPG_DALIA_TUNA`。填写镜像站实际存在的完整 ZIP 地址。镜像需支持 Range 请求且归档尾部 SHA-256 与原发布版一致。未配置或版本检查未通过时继续检查下一来源。单个文件另做 ZIP CRC 检查，缓存留在本地。本轮未找到清华或阿里云可验证的同版 DaLiA，使用锡根大学原版继续下载。49 项测试通过。

### 第六阶段 · DaLiA 复核

评价后执行 `.venv/Scripts/python -m scripts.audit_dalia`。检查每个窗口的原始标签、模型和随机种子覆盖、受试者隔离、折数及窗口 MAE。另对每位受试者先平均各轮窗口绝对误差，再等权汇总。以人为单位抽样 10,000 次估计相对 5B 的配对差值区间，避免将重叠窗口当作独立样本。区间仅反映固定折外预测的抽样波动。50 项测试通过。

### 2026-12-15 · DaLiA 评价完成

已完成上次暂停的 S7、S8、S9，15 人全部通过 ZIP CRC 检查。8 秒窗、2 秒步长得到 64,697 段，4 个模型共 776,364 条折外预测。每人的窗口在每轮只进入一个测试折。所有模型使用相同划分和训练折标准化，内层按人分组选择 Ridge 系数。

|编码器|按窗口 MAE ± 三轮标准差（bpm）|按人等权 MAE（bpm）|
|---|---:|---:|
|随机初始化|12.08 ± 0.18|12.24|
|官方权重|7.95 ± 0.18|8.03|
|5B|9.86 ± 0.20|9.99|
|5C|8.54 ± 0.17|8.63|

5C 相对 5B 的按窗口 MAE 下降 13.5%，按人等权差值为 −1.36 bpm，配对 95% 区间 [−1.89, −0.97]。两种汇总下排序一致。官方权重仍最优。5C 在 PPG-BP 的心率 MAE 却升高了 0.38 bpm。两项任务的采集环境、窗口及聚合方式不同，现有证据支持 DaLiA 上的改善，尚不能推广到所有心率任务。

[窗口汇总](docs/results/stage6/dalia.csv) · [逐轮记录](docs/results/stage6/dalia_scores.csv) · [受试者等权分析](docs/results/stage6/dalia_participants.csv) · [更新后的腕带图](docs/results/stage6/wrist.png)

当前完成 PPG-BP、PPG-DaLiA、WESAD 和 ECSMP。原始波形、逐窗预测及权重仅保存在本地。

### 第七阶段 · 跨数据集消融

在项目根目录设置 `$env:PYTHONPATH="src"`，执行 `.venv/Scripts/python -m scripts.stage7`。依赖完整的 5B 权重、训练清单和第六阶段本地输入与折外预测。五组原始消融加三种改进各自的 S3、S4、Full 共 14 个检查点，冻结编码器，在 WESAD、ECSMP、DaLiA 上重新提取特征和训练下游模型。逐项检查权重哈希、训练条件、采样摘要、受试者分组、折及标签。Full 与第六阶段 5B 逐条比对，绝对容差 10⁻⁶。每组结果写入 outputs/stage7，完整文件可续用。PPG-BP 沿用此前同一批检查点的折外预测。

#### 第七阶段统计协议

运行 `.venv/Scripts/python -m scripts.stage7_stats`。纳入 14 个受控检查点及随机、官方、5C 三个外部参照。七项任务分别计算三轮折外 MAE 或 AUROC，不混合单位。比较 S4−S3、S2−S1、Full−S4、S4−S1、Full−S2、Full−S1 及 A/B/C 各自对 S3、S4、Full 原版的变化。增益均为正值更好。

每个任务整组配对重采样 10,000 次，PPG-BP 使用重复波形关联组，其他数据使用受试者，三轮和所有模型共用抽样权重。输出单项百分位区间和按任务对 15 个对比使用最大标准化偏差构造的近似同时区间，不作跨任务联合校正。分类直接计算加权正负样本对，平分并列，任一轮缺类的抽样剔除。53 项测试通过。

#### 第七阶段结果与图表

运行 `.venv/Scripts/python -m scripts.stage7_plot` 从汇总 CSV 绘图。完成 4 个数据集、7 项任务、14 个受控模型及 3 个外部参照，汇总 3,343,033 条折外记录（含复用记录），119 个模型任务组合、105 个配对比较。仅提交汇总数据、校验清单与图表。

[性能矩阵](docs/results/stage7/performance.png) · [配对效应](docs/results/stage7/effects.png) · [各轮指标](docs/results/stage7/summary.csv) · [增益与区间](docs/results/stage7/effects.csv) · [检查点摘要](docs/results/stage7/audit.json)

S4 相比 S3 的 PPG-BP 收缩压 MAE 降低 1.64 mmHg，DaLiA 心率 MAE 升高 1.07 bpm。加入形态分支及联合调度的效果依赖任务。

#### 第七阶段分析报告

[中文报告与复跑命令](docs/stage7.md) · [表征诊断](docs/results/stage7/geometry.csv) · [任务排序相关](docs/results/stage7/spearman.csv)。执行 `.venv/Scripts/python -m scripts.stage7_rank` 复算。14 个受控模型中，有效秩与负 MAE 的 Spearman 相关在 PPG-BP 收缩压上为 +0.670，在 DaLiA 心率上为 −0.859。A-Full 与 C-Full 对原始 Full 的 DaLiA 增益分别为 0.443、0.283 bpm，但未超过原始 S3。保留各任务独立结果，避免按有效秩统一选择模型。第七阶段已完成，53 项测试、Ruff 与 mypy 通过。

#### 交互式研究进展报告

汇报改用离线 HTML。项目根目录运行 `.venv/Scripts/python -m scripts.build_progress`，用浏览器打开 `../output/DNA-PPG-progress.html`。页面展示阶段 1–7 的进展，支持切换实测波形、七项任务、下游划分种子、外部参照、配对区间和三项 PPG-BP 折外预测。

[生成器](scripts/build_progress.py) 使用 [页面模板](docs/progress.template.html)、第七阶段 summary.csv 和 effects.csv，以及本地的 `data/5b/vital.npz`、`outputs/5b/diagnostic_indices.npy`、`outputs/5c/predictions.csv`。页面内嵌两段波形和按人汇总的预测，省略受试者编号。请将生成文件保留在本地，不上传到公开仓库。

界面更新采用浅灰背景、半透明吸顶导航和蓝紫渐变波形，按窗口宽度重绘坐标。重新生成后刷新浏览器即可查看，实验数据和评价口径保持不变。

### 第八阶段　跨预训练种子验证

在项目根目录设置 `$env:PYTHONPATH="src"` 后运行 `.venv/Scripts/python -m scripts.stage8_train`。复用 5B 的种子 42，新增 142 和 242，分别训练 S3、S4、Full。固定数据、教师、批量 128 和 6,290 步，种子控制初始化与每轮采样、增强。按轮恢复，新增模型保存在 `outputs/stage8/<seed>`。主比较为 S4 相对 S3 在收缩压与 DaLiA 心率上的增益方向。补充比较 Full 相对 S4、Full 相对 S3，并报告全部七项任务。预训练种子与下游划分种子分开统计。

运行 `.venv/Scripts/python -m scripts.stage8_eval` 验证训练记录并评估所有种子。可加 `--seed 42` 单独复核基线，已核对 21 项任务与模型组合的三轮指标，绝对差均在 1e-10 内。每个预训练种子、任务内对三项对比计算 10,000 次配对重采样区间，正值表示改善。`positive_seeds` 只统计下游划分，不能作为独立预训练次数。

执行 `.venv/Scripts/python -m scripts.stage8_report` 汇总完整的 3 × 3 × 7 组指标及配对比较。脚本检查模型摘要与 90 条训练轮次记录，输出到 `docs/results/stage8`。`training_sd` 是三个预训练种子各自三轮均值的样本标准差，`split_sd` 是每个编码器在三轮下游划分上的标准差再取平均。

下游评估现在可按单个已完成的编码器缓存 DaLiA 折外预测，完整评估仍会核对权重 SHA-256、标签、行号和划分。该优化允许较耗时的逐窗回归与后续训练并行。

[第八阶段报告](docs/stage8.md) · [配对增益图](docs/results/stage8/gains.png) · [三种子结果](docs/results/stage8/contrasts.csv)。六次新增预训练及四个数据集的复核均已完成。S4 相比 S3 的收缩压 MAE 平均下降 0.974 mmHg，DaLiA 心率 MAE 平均上升 1.555 bpm。两项各九种组合方向一致，收缩压有两个预训练种子的同时区间包含零。57 项测试、Ruff 和 mypy 均通过。

离线报告新增“种子验证”视图。`scripts.build_progress` 读取 `docs/results/stage8/metrics.csv` 和 `contrasts.csv`，支持七项任务、三组对照和逐种子分数。模型表现及组件消融视图保留第七阶段的单种子口径。已通过 Edge 桌面与移动宽度交互检查。

### 2026-12-16　独立复现审计

[审计报告](reproduction_audit/09_final_reproduction_report.md) · [复核数据](reproduction_audit/tables/comparison.csv) · [问题清单](reproduction_audit/08_issues_and_solutions.md)。按审计分级为 Stage 5，已完成缩减规模的独立预训练并覆盖四个数据集七项任务。项目内部阶段编号与审计分级相互独立。运行 `.venv/Scripts/python reproduction_audit/render.py` 生成本地交互报告。

### 对话与版本记录

[项目上下文和修改索引](PROJECT_CONTEXT.md) 按阶段汇总复现决定、实测结论和未完成事项。后续项目对话按 [协作规则](AGENTS.md) 持续追加。

### 第九阶段　数值稳定性

[9A 真实标签回放](docs/stage9.md) 复用 5B 和 5C 首轮批次，新增全行稳定归一化和独立的训练集尺度回退。两队列全零行均降至 0。原 official 路线不变，尚未验证对下游指标的作用。

[9B 论文路径与轻量验证](docs/stage9.md) 使用 5C 数据，每批 128 人、每人两段。在仓库根目录设置 `$env:PYTHONPATH="src;."` 后运行 `.venv/Scripts/python -m scripts.stage9_paper`，默认仅验证三个独立调度位置，附加 `--fallback` 比较训练集尺度回退。未执行正式长训。

2026-12-24 用合成输入对论文配置另做短测，RTX 4070 SUPER 每批 256 段的中位耗时为 86.06 ms。全量排期假设见[项目记录](PROJECT_CONTEXT.md)，不计入复现结果。

### 手环数据接入检查

官方、5C 与第八阶段 Full（种子 242）冻结编码器已通过单通道手环 PPG 前向检查。输入为 125 Hz、1,250 点，输出为 512 维特征。血压外部验证还需要在源域拟合并冻结特征标准化器与回归器，按受试者隔离目标测试集。该检查未产生手环血压误差指标。

### 跨设备血压验证

设置 `$env:PYTHONPATH="src;."`，指定本地试配批次 `$batch` 和新目录 `$root="outputs/transfer_v1"`。运行 `.venv/Scripts/python -m scripts.transfer_split $batch $root`。检查标签和时间，排除短窗及全部重复波形组，锁定受试者独立划分、输入处理与评价方案。原始清单和样本仅保留本地。

将 `$src` 指向含 fold_assignments.csv 的 AuroraBP 目录。运行 `.venv/Scripts/python -m scripts.transfer_source $src $root`，复核十折受试者清单，冻结官方编码器，逐折在训练集拟合 StandardScaler 和 Ridge，在验证集按受试者等权 MAE 选参，逐人仅计一次折外结果。每折系数、标准化参数和测试预测写入本地 source 目录。

运行 `.venv/Scripts/python -m scripts.transfer_eval $root`。校验切分、源码与模型摘要后，仅在手环测试组执行十折等权预测。比较训练均值基线，按人配对重采样 10,000 次。输出个人等权、个人平均血压误差及逐条统计，含时差和完整窗口对照。

运行 `.venv/Scripts/python -m scripts.transfer_report $root --folder final`，用浏览器查看本地 `final/index.html`。首次直接迁移未优于源域均值基线。详见[实验协议与复跑说明](docs/transfer.md)。图表、个体信息和参数只保留本地。

### 手环回归适配

`scripts.adapt_morph` 比较源域与手环训练集的波形偏度、斜率和谱能量。`scripts.adapt_audit` 校验工作簿行号、标签、首选窗口、方向标记、带通、基线校正和锁定输入。智能反转用于质控，导出时恢复设备方向。所有实测明细仅保留在本地。

运行 `scripts.adapt_fit` 在手环训练集拟合新的 StandardScaler 与 Ridge，验证组逐指标选择正则强度。方向翻转和额外带通仅在验证集诊断。固定原 5 秒方案，锁定头部参数后再评估。

运行 `scripts.adapt_eval` 验证源域参数、当前适配头、测试行序与归档预测，按受试者配对比较直接迁移、训练均值、训练残差偏置校正和目标回归。重训优于直接迁移，未确认优于目标训练均值。

[适配实验复跑说明](docs/adapt.md) 给出审计、拟合、评估和本地报告生成顺序。`scripts.adapt_report` 汇总方向、滤波、时差、配对误差及个体内变化。
