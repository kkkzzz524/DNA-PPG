# DNA-PPG 第一阶段审查 · 2026-12-14

基准为 IJCAI 2026 论文第 3、4 节和 [作者仓库固定提交](https://github.com/yyzyyz001/DNA-PPG/tree/ef11407214d0f8b2c61607f781a976d0e98426ea)。下列行号对应本地 reference/DNA-PPG。审查为静态检查及权重读取，尚未运行原始训练。

|定位|发现与复现处理|
|---|---|
|models/resnet.py:157|以 ResNet1D 为主干。README 示例导入的 models.resnet1d 与实际文件名不符。下一阶段核对 dense 前后特征和全部键名。|
|dataset.py:129|采样器按受试者建索引。后续检查跨库 ID 隔离、同人不同片段及单片段受试者。|
|train.py:311,342|Adam 与正文一致。默认 50 轮，正文 10 轮。official 配置记录默认值，不能据此推断公开权重实际训练轮数。|
|train.py:116,130–132,367|实际控制生理损失占比的是 sup_weight。默认前半程余弦增长后保持，论文 3.4 节为全程线性增长。与学习率预热分别测试。|
|train.py:362 与 losses.py:111|生理分支默认温度 0.2，预测概率分母包含自身。论文式 1 温度 0.1 且排除自身。需在 softmax 前处理对角线并避免零乘负无穷。|
|losses.py:32|源码用 1.4826 倍 MAD，式 6 用 MAD。后续分别测试零尺度、整列缺失及目标行归一化。|
|train.py:374|默认 TF-C 文件位于作者训练目录。仓库跟踪的 pt/pth 文件只有主模型，启用 TF-Soft 前需取得或重训教师，不能用随机参数替代。|
|downstream/outcome_regression_all.py:48|提供 Ridge 回归。后续核查受试者划分和训练折内调参，再比较表 3。|

README 标注 MIT，当前快照根目录未见独立 LICENSE 文件。保留上游原目录，工程未复制其实现。

## 验收记录

- Git 完整性检查通过。权重以 weights_only 模式在 CPU 读取，model 下 266 个张量均为有限值。摘要见 reference.json。
- Windows、Python 3.10.20、PyTorch 2.3.1+cu121、torchvision 0.18.1+cu121、RTX 4070 SUPER。GPU 合成张量前向和梯度验证通过。
- uv pip check 通过，配置测试 2 项通过，Ruff 和 mypy 检查通过。
- 中文目录下可编辑安装的路径解析失败，采用普通安装。修改 src 后用 uv sync --locked --no-editable --reinstall-package dna-ppg 刷新已安装包。
- 当前验证不覆盖主干严格加载、训练显存、原脚本全部第三方依赖或下游指标。
