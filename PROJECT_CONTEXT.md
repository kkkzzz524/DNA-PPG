# DNA-PPG 对话摘要与修改记录

用于换对话后接续工作。本文件记录用户要求、项目决定、验证结果和具体修改。最近的工作在文末，项目研究阶段和审计 Stage 是两套尺度。

## 接续要点

- 目标为复现 IJCAI 2026《DNA-PPG: A Foundation Model for Photoplethysmography via Dual Neighborhood Alignment》。原文在工作区的 `毕设文献/DNA-PPG_IJCAI2026.pdf`。先看原文，再核对 [官方版本](https://github.com/yyzyyz001/DNA-PPG/tree/ef11407214d0f8b2c61607f781a976d0e98426ea)，差异并列记录。
- 在 [项目分支 reproduction](https://github.com/kkkzzz524/DNA-PPG/tree/reproduction) 工作。每步改进单独提交，更新 README、此文件并推送。开源下载优先清华或阿里云可用镜像，保留来源及完整性校验。尚无 MESA、SDB、VitalVideos 授权数据。不得把缺项当成实测。
- Windows PowerShell 进入 dna-ppg，设置 `$env:PYTHONPATH="src;."`，使用 `.venv/Scripts/python -m pytest -q`、`.venv/Scripts/ruff check src scripts tests`、`.venv/Scripts/python -m mypy`。本机 RTX 4070 SUPER 12 GB，PyTorch 2.3.1+cu121。原始数据、个体预测、权重和含个体图像的网页仅保留本地。
- 研究汇报使用 `../output/DNA-PPG-progress.html`，审计入口为 `reproduction_audit/index.html`。已弃用并清理 PPT。离线页面生成方法见 README 和 [审计目录](reproduction_audit/README.md)。
- 本轮用户明确选择先做数值修复、论文训练路径和轻量验证，暂不长训。显式获准后再开展耗时训练、大型依赖安装或数据下载。只保存新实验，保留历史权重、5B/5C 及审计原始结论。

## 关键结论和证据

[审计](reproduction_audit/09_final_reproduction_report.md) 截止 36fc883，审计分级 Stage 5，综合 57.18/100。覆盖 4/6 个下游集、7/10 项任务，尚缺图 3–4 对照与表 3 七个同协议基线。该分数只针对当时版本，新增代码需另验收。
5C 是 5B 的扩容，不能叠加计数。5B 为 98 人 100,468 段，5C 为 195 人 200,673 段，其中 176 人 180,830 段训练，19 人 19,843 段留出。TF-C 教师 4 轮后冻结，DNA-PPG 学生 10 轮。历史运行选 official、批 128，和论文计算路径有差异。

|5C 主任务|论文|自主 5C|
|---|---:|---:|
|PPG-BP 收缩压 / 舒张压 MAE|11.92 / 6.62|15.515 / 8.860|
|PPG-BP / DaLiA 心率 MAE|3.90 / 13.87|4.703 / 8.535|
|WESAD 效价 / 唤醒 AUROC|0.737 / 0.602|0.511 / 0.401|
|ECSMP TMD AUROC|0.665|0.366|

详细区间、官方权重与随机参照见 [comparison.csv](reproduction_audit/tables/comparison.csv)。仅 DaLiA 达到数值 S，协议仍不同。5C 首轮回放 12,855 / 180,736 个生理目标行全零。教师选择与诊断池交集 246 段。WESAD 现用 30%/70% 分位，ECSMP 使用训练折中位数，有待统一。

## 早期对话与基线

早期阶段合并于 `8e644ce`，不虚构此前的逐轮提交。各次主要请求及对应改动如下。

|顺序|请求与落地文件|
|---|---|
|规划、阶段 1|确定分阶段复现，建立独立包、uv.lock、reference.json、scripts/restore.ps1 和 verify.py，固定官方源码与权重。|
|阶段 2|实现 models/backbones/resnet1d.py 与 checkpoint.py，compare_resnet.py 对齐 18 个块及两个输出，参数 4,993,024。|
|阶段 3|ppgbp.py 完成 219 人 657 段的预处理、特征聚合和 Ridge。sensitivity.py 补充多种子、Dense/Pooling、预处理策略与嵌套分组验证。|
|阶段 4|alignment.py、pretraining.py、models/tfc.py 及 check_alignment.py 核对公式 1–8、两类实现、增强、正对与梯度。|
|阶段 5A|按先教师后学生的决定，prepare_vital.py、train_teacher.py、train_dna.py 跑通 12 人 3,909 段先导训练。|
|阶段 5B|build_5b.py、train_5b.py、evaluate_5b.py 完成十万段预训练、表征诊断和随机、官模、自训对照。|
|表 4 与补充|ablate_5b.py、score_ablation.py 跑 S1、S2、S3、S4、Full。audit_targets.py 定位生理目标下溢，spo_fallback.py 验证变体 A。形成阶段图表和报告。|
|版本管理|用户指定 GitHub 仓库，要求每步改进更新 README、Git 和 GitHub。缺少获准数据时先推进可取得的数据集。|

## 逐次修改索引

以下为审计结束前全部后续提交，按提交先后排列。可运行 `git show --stat 提交号` 查完整文件清单。

|提交|具体改动|
|---|---|
|53076a2|alignment.py、phys_variants.py 与测试新增 B，仅修复全零行，保留活跃行。|
|86ca6b6|发布 B 的配对结果及不确定性。|
|b915d3a|新增 C，自适应加权与稳健归一化测试。|
|7eee2a3|发布 C 与原五组对比。|
|450963c|5C 扩容、保留 5B 留出身份、隔离训练产物。|
|a0eff31|保存扩容队列检查与教师检索结果。|
|92fa2e6|plot_expansion.py 及扩容对比，固定诊断池与 PPG-BP 折。|
|0969930|fetch_wrist.py、wrist_data.py、wrist_eval.py 加入源校验及按人评估。|
|517830e|plot_wrist.py 与 ECSMP 纳排、腕部分类结果。|
|14bbc7d|按用户要求记录进度并暂停，保留 DaLiA 获取状态。|
|593e282|恢复推进，增加清华、阿里云镜像优先规则和版本检查。|
|a6192a4|audit_dalia.py 校验折号与按人等权指标。|
|27bbc66|完成 DaLiA 15 人 64,697 窗并发布心率结果。|
|2d51fd3|stage7.py 校验权重、批次与四个目标域的匹配。|
|21f1d4d|stage7_stats.py 实现按人配对 Bootstrap 与任务内同时区间。|
|b272fa8|stage7_plot.py 发布 119 组指标和 105 项对比。|
|f3912a1|stage7_rank.py 及 [跨域分析](docs/stage7.md) 解释有效秩与任务排序。|
|8f31244|前期汇报、真实图版 PPT 按要求删除，build_progress.py 和模板生成离线 HTML。|
|295bea0|按 Apple 风格调整导航、排版和自适应真实波形。|
|794283a|stage8_train.py 在 5B 复用 42，新增 142、242，固定教师并重训 S3、S4、Full。|
|7c6430f|stage8_eval.py 逐行匹配四集，复核种子 42 基线。|
|3cad538|stage8_report.py 分离学生预训练波动与下游划分波动。|
|7d29b66|允许 DaLiA 单编码器预测缓存与训练并行。|
|7fb5f8e|[第八阶段](docs/stage8.md) 新增六次训练。S4 比 S3 的收缩压误差平均降 0.974 mmHg，DaLiA 心率误差升 1.555 bpm。|
|36fc883|HTML 增加种子对比视图。|
|489e0b4|独立审计，九份报告、八组图、检查点及分类与回归回放。57 项测试通过。详见 [审计问题清单](reproduction_audit/08_issues_and_solutions.md)。|

## 按序待办

1. 已完成 9A 数值稳定性修复及真实目标回放。
2. 已完成 9B 论文训练入口及轻量验证，未做长训。
3. 获准后分离投影头、单正样本和线性 α 的影响。
4. 核对 WESAD 和 ECSMP 标签规则并与旧结果并列。
5. 评估真实批量 256、模型容量和 α 敏感性。
6. 依次补齐手工、TF-C、SimCLR、BYOL、Chronos、MOMENT、PaPaGei-S 与授权数据。

## 会话记录

### 2026-12-16　建立项目记忆并启动第九阶段

- 要求将过往对话压缩为可追踪的 Markdown，此后每次项目对话持续维护并同步 GitHub。
- 本次先建立 PROJECT_CONTEXT.md 与 AGENTS.md，添加 README 入口，并据仓库历史回溯至 489e0b4。原始对话和临时文件未上传。
- 本轮资源范围为轻量验证。后续修改按实际结果追加。
- 1c76a54 记录历史索引和维护约定。9A 改动 alignment.py、stage9_targets.py 与测试，保留旧路径，新增 FP64 归一化和训练集尺度回退。[真实标签回放](docs/stage9.md) 中 5B / 5C 的零行从 5,752 / 12,855 均降至 0。4 个新测试通过，仅验证目标矩阵。
- 8008fe3 完成 9A。9B 新增 `scripts/stage9_paper.py`、`tests/test_stage9_paper.py`，扩展 `Student.forward`，保存两份短测日志至 `docs/results/stage9/`。5C 每批 256 段、单正对、投影头和线性 α 的三处调度测试通过。两路批次摘要一致，源码哈希已核对。65 项测试、Ruff、mypy 通过。十轮仅枚举索引，未长训，尚无新下游分数。下一步待用户授权后再做第 3 项受控实验。

### 2026-12-24　文献模型训练时间评估

- 根据用户的跨文献算力评估请求，在仓库外用合成输入测量 e1e6c9b 的论文配置。RTX 4070 SUPER、批量 256、冻结随机初始化 TF-C，预热 8 步后同步计时 32 步。学生含增强、教师前向和 Adam 更新的中位耗时 86.06 ms，独立增强 19.48 ms。未加载受试者数据，未保存权重。
- 论文 10,787,690 段、10 轮按丢尾共 421,390 步。假设另留 10%–40% 开销，本机约 11.1–14.1 小时。保留增强开销、其余部分假设加速 1.2–2.2 倍，单张 RTX PRO 6000D 约 6.4–12.3 小时，未实测。不含教师另训。已复算本地预算，详见工作区 output/training_time_20261224/。仓库仅更新 README 和本记录，无训练代码、权重或复现指标变化。待实际数据和目标硬件计时，第九阶段长训仍待授权。

### 2026-12-24　模型训练状态和手环数据验证条件

- 按用户要求检查训练进程、产物及手环适配性。未发现运行中的训练，5C 学生完成 10 轮，第八阶段新增六次训练各 10 轮、6,290 步。第九阶段仍为短测。上次计时说明见 6799fde。
- 本地独立检查按质控索引取窗，重采样、标准化并为短窗对称补零。官方、5C、Full 242 三套冻结编码器均通过 1,250 点输入和非零有限 512 维输出检查。仅更新仓库 README 与本记录。本地检查材料见工作区 output/wrist_check_20261224/。未保存个人特征，未训练或改动模型。
- 历史 PPG-BP 回归按折拟合。下一步需核对重复波形的标签归属、测压时刻与袖带干扰，按受试者隔离测试集，在源域拟合并锁定标准化器及回归器后再做跨设备验证。使用目标域标签的适配实验单独报告。尚无手环血压性能结论。

### 2026-12-24　AuroraBP 到手环的冻结迁移

- 要求依次完成筛选、划分、源域 Ridge、跨设备验证和图表。新增 transfer_split.py 和测试，固定种子 42，保留中心差不超过 300 秒的连续 10 秒窗，重复组整体排除。3 项测试通过，逐行核对清单和受试者隔离，锁定中央 5 秒主方案与对照。未合并补切，未长训。下一步拟合源域。

- 5b84f3d 锁定目标划分。新增 transfer_source.py 及 3 项测试，核对 30 份清单，提取 10,011 × 512 特征，保存十套源域参数和校验值。AuroraBP 528 人折外等权 MAE 为 13.89 / 9.42 mmHg。重新加载全部系数回放一致，测试标签扰动不改变本折预测。下一步只在已锁定的外部测试组推理。

- b51458f 固定源域训练。新增 transfer_eval.py 及单元测试，外部测试只用锁定的十折平均预测。逐人等权结果未优于训练均值基线。重新拟合回放最大差异小于 10⁻¹² mmHg。未用目标数据拟合或选择模型。下一步生成本地报告，测试集已评估，应保留首次结果。

- 2b6e276 完成外部验证。新增 transfer_report.py、HTML 模板与 docs/transfer.md。报告含误差与配对区间、Bland–Altman、时差和长度对照、血压分层及特征偏移。收缩压相对基线较差，舒张压配对差值区间跨零。已核对图像与离线引用，72 个测试、Ruff、mypy 通过。保留首次结果，后续先检查配对和设备处理，仅在开发组设计适配。未执行第九阶段长训。

### 2026-12-24　手环信号复核与回归适配

- 用户要求先核对方向、滤波和配对，后续只拟合手环 Ridge。新增 adapt_audit.py、adapt_morph.py 与 3 项测试。核对原始工作簿、候选首位与全部锁定波形。确认智能反转后导出恢复原方向，源域与手环训练组斜率不一致。带通和基线回放通过。测压事件语义未确认。保留原输入与分组。

### 2026-12-25　冻结编码器与配对比较

- ec6182e 完成信号复核。新增 adapt_fit.py 和隔离测试，冻结同一官方编码器，沿用原划分。两个输出验证选优均为 1,000。对照包含手环训练均值和源域预测的训练残差校正。仅在验证组试验方向和附加滤波，主方案未改。2 项测试通过，待测试集配对比较。

- 78cf50e 锁定训练。新增 adapt_eval.py 与 2 项测试。复核相同窗口及归档预测，按人配对比较并补充个体内变化。Ridge 相对直接迁移的两项差值区间低于零，与目标均值的差值均跨零。固定批次的独立 SVD 重拟合回放一致。下一步汇总图表。

- c4a55a4 完成配对统计。新增 adapt_report.py、HTML 模板和 docs/adapt.md。核对三张图、五张表、数据和内嵌引用。79 项测试、Ruff、mypy 通过。目录 outputs/adapt_v1/final 仅在本地。原批次重放一致，改变特征提取尾批大小会产生极小数值差异。未启动长训。下一步核对设备极性和测压时间语义，另留受试者确认。
