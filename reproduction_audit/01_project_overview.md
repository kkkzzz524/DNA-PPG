# 01　项目与证据范围

2026-12-16。审查起点为 Git 分支 reproduction 的 36fc883。以本地 9 页 IJCAI-26 论文（6984–6992 页）为主，已逐页读取并复核第 3–7 页图版。PDF 的 SHA-256 为 BF0A9DA2D8C515D55641579D814E4CFA861FD21203BEFC973058A8F0F11E5E89。[官方源码固定版本](https://github.com/yyzyyz001/DNA-PPG/tree/ef11407214d0f8b2c61607f781a976d0e98426ea) 取自本机 reference/DNA-PPG，工作区干净。后文 官方/ 表示该目录，其他代码路径从 dna-ppg 根目录起算。锁定文件 reference.json 中的权重摘要 e0895e10…9068ded3 与实物一致。

## 项目树

按递归清单分组，省略 .git、.venv、缓存及本次审计目录。共 2,393 个文件，37,870,227,261 字节，含 63 个 pt、1,021 个 CSV、61 个 JSON、60 个压缩预测文件、28 个 PNG 和 18 个 SVG。未检出 TensorBoard 事件文件。详细路径和选定文件哈希在本地 logs/files.csv，目录容量见 [tree.csv](tables/tree.csv)。

~~~text
dna-ppg/
├── configs/{paper,official}.yaml
├── reference.json · pyproject.toml · uv.lock · .python-version
├── reference/DNA-PPG/    官方训练、预处理、模型、下游、基线
├── checkpoints/dna_ppg.pt    发布权重
├── data/
│   ├── raw/     VitalDB CSV、ppgbp.zip、stage6/{dalia,wesad,ecsmp}
│   ├── vital_pilot.npz
│   └── {5b,5c}/    候选 manifest、聚合 vital.npz，病例缓存集中在 5b
├── src/dna_ppg/
│   ├── config.py · alignment.py · pretraining.py · tfc_loss.py
│   └── models/{backbones/resnet1d,checkpoint,tfc}.py
├── scripts/
│   ├── restore.ps1 · verify.py · compare_resnet.py · check_alignment.py
│   ├── vital_pilot.py · prepare_vital.py · build_5b.py · fetch_wrist.py
│   ├── train_teacher.py · train_dna.py · train_5b.py · expand_vital.py
│   ├── ppgbp.py · sensitivity.py · evaluate_5b.py · wrist_{data,eval}.py
│   ├── ablate_5b.py · score_ablation.py · audit_targets.py · phys_variants.py
│   └── stage7*.py · stage8*.py · build_progress.py
├── outputs/
│   ├── teacher/ · dna_pilot/ · ppgbp/ · sensitivity/
│   ├── 5b/{ablation,spo_fallback,stable,adaptive}/
│   ├── {5b,5c}/{teacher,encoder,dna_last,tfc_last,best}.pt 及 JSON、预测、划分
│   ├── stage6/    腕部特征、逐条预测
│   ├── stage7/    压缩预测、配对统计
│   └── stage8/{42,142,242}/    核验摘要、新增权重和预测
├── tests/ · docs/results/ · docs/progress.template.html
└── reproduction_audit/    审计脚本、九份报告、tables、figures、logs
~~~

官方 dataset.py:56–174 用 Dataset、SubjectBatchSampler 与 DataLoader。本地 train_5b.py:102–194 直接从 NPZ 取张量，用 PairSampler 生成行号、按批切片。没有照搬 DataLoader 接口，存在实际可执行的等效批处理路径。

## 环境与复查

Python 3.10.20，PyTorch 2.3.1+cu121，torchvision 0.18.1+cu121，CUDA runtime 12.1，cuDNN 8907，驱动 610.88，RTX 4070 SUPER 12,282 MiB。NumPy 1.26.4、SciPy 1.15.3、pandas 2.3.3、scikit-learn 1.7.2。uv 离线检查 65 个包，57 项原项目测试通过。审计仅使用本地数据，无完整训练或新增大型依赖。

在原始数据及既有输出齐全的项目根目录执行。先创建新的审计副本以留存历史输出。脚本对缺少本地数据的环境不构成自动安装或下载说明。

~~~powershell
$env:PYTHONPATH="src;."
$env:PYTHONDONTWRITEBYTECODE="1"
$env:MPLBACKEND="Agg"
$env:PYTHONUTF8="1"
uv pip check --python .venv/Scripts/python.exe --offline --no-cache
.venv/Scripts/python -m scripts.verify
.venv/Scripts/python -m pytest -p no:cacheprovider -q
foreach ($name in 'inventory','smoke','evidence','results','replay','crosscheck') {
    .venv/Scripts/python "reproduction_audit/$name.py"
    if ($LASTEXITCODE -ne 0) { throw $name }
}
~~~

[运行检查](logs/smoke.json) 逐项记录命令、输入输出、代码行、耗时、错误与设备。峰值是该测试期间本进程 PyTorch 已分配显存峰值，含尚未释放的前置张量。CPU 项为 null。另见 [依赖](logs/dependencies.txt)、[测试](logs/tests.txt)、[GPU 与权重](logs/verify.txt)、[腕部回放](logs/replay.txt)、[交叉核对](logs/crosscheck.txt)。每项实测的证据范围见各章。
