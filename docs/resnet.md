# 第二阶段 · ResNet-1D 验证记录

## 结构选择

以 reference.json 固定的提交为准。上游 train.py 的 default 分支及权重首层 [32,1,3] 一致。README 和 downstream/feature_extraction_dnappg.py 第 124 行的 64 与实际文件冲突，strict=False 也无法忽略同名参数的尺寸差异。对照时直接实例化未改动的 models/resnet.py，显式指定 32。

输入为 [B,1,1250] 的 float32 波形。18 个残差块每四块增加通道，依次为 32、64、128、256、512。第 2、4、…、18 块下采样，最后时间长度为 3。第一块跳过首个 BN 的计算但保留其状态。主干含 dense 共 4,993,024 个参数，严格加载全部 266 个状态条目。

forward 返回 (dense, pooled)。两者形状都是 [B,512]。后者为时间维平均值，前者为其线性变换。按上游 downstream/feature_extraction_dnappg.py 第 40 行，extract_features 返回前者。

## 使用与复验

在工程根目录运行。源码改动后先用 uv sync --locked --no-editable --reinstall-package dna-ppg 刷新安装包。测试直接读 src，比较脚本使用已安装包。

```python
import json
from pathlib import Path
import torch
from dna_ppg.models import load_pretrained

lock = json.loads(Path("reference.json").read_text(encoding="utf8"))
model = load_pretrained(Path("checkpoints/dna_ppg.pt"), sha256=lock["sha256"], device="cuda")
with torch.inference_mode():
    features = model.extract_features(torch.randn(2, 1, 1250, device="cuda"))
print(features.shape)
```

```powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/compare_resnet.py
```

比较脚本检查上游模型文件与固定提交的差异，然后执行该文件。两边分别严格加载同一权重，使用 eval 和 inference_mode。随机种子 42，绝对容差 1e-6，相对容差 1e-5。输出写入 outputs/resnet_comparison.json。

|合成信号|批量 × 长度|CPU 最大绝对误差|RTX 4070 SUPER 最大绝对误差|
|---|---:|---:|---:|
|标准正态|4 × 1250|0|0|
|负值|1 × 1249|0|0|
|全零|1 × 1250|0|0|
|标准正态|2 × 1251|0|0|

每行每设备比较 18 个块和 2 个输出，合计 160 次。结果表示同设备上两个实现的推理一致性，未比较 CPU 与 GPU 之间的差异。训练模式单独验证梯度可回传。真实 PPG 的下游精度将在第三阶段评估。
