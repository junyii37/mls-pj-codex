# mynn · Codex 优化版

本仓库基于机器学习系统课程项目 [junyii37/mls-pj](https://github.com/junyii37/mls-pj)（[原始版本 fcb6fee](https://github.com/junyii37/mls-pj/tree/fcb6fee824dd3cc9fecdbfee7fade71e9b556d1f)）。原始框架和课程实验由[原项目团队](https://github.com/junyii37/mls-pj/graphs/contributors)共同完成。

**本版的代码审查、缺陷修复、算法优化、测试编写和性能验证均由 OpenAI Codex 独立完成。** 优化目标由项目作者提出。本版保留手写反向传播，优先改进可跨平台使用的算法。

- [正确性修复](https://github.com/junyii37/mls-pj-codex/commit/2f1efc2013082a12768a3c954897efc71916d2f7) 覆盖非方形输入、步长不能整除、空洞卷积、残差连接和归一化等问题。
- [性能优化](https://github.com/junyii37/mls-pj-codex/commit/409baca37feb43837057a06a8f76d8173cd31dad) 加入卷积算法选择、窗口复用、分块计算和只求输入梯度的反向传播。文中的[性能对比](#本地基准)以修复后的版本为基线。

## 项目简介

一个从零实现的卷积神经网络框架，用 MNIST 和 CIFAR-10 演示分类、反向传播与对抗训练。卷积、残差块、损失函数和优化器均手写梯度或更新规则。NumPy 负责 CPU 计算，CuPy 可用于 CUDA。训练脚本用 torchvision 读取和增强图像，测试用 PyTorch 的自动微分独立核对梯度。

## 快速开始

建议使用 Python 3.12。只研究层和优化器时，安装基础包 `python -m pip install -e .` 即可。训练、画图和运行测试需要额外依赖。

```bash
git clone https://github.com/junyii37/mls-pj-codex.git
cd mls-pj-codex
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,dev]'
python -m mynn.cli train mnist --limit 1024 --num_epochs 3 --no-augment
python -m mynn.cli test mnist
```

首次使用会下载数据至 `dataset/`。默认优先使用可用的 CuPy 设备。可以设置 `MYNN_BACKEND=numpy` 强制使用 CPU，或在安装了匹配本机 CUDA 的 CuPy 后设置 `MYNN_BACKEND=cupy`。请在导入 mynn 之前设置。

```bash
python -m mynn.cli train mnist --num_epochs 5
python -m mynn.cli train cifar10 --batch_size 64 --num_epochs 100
python -m mynn.cli test cifar10 --model_path path/to/best_model.pickle
python -m mynn.cli --help
```

原有的四个入口仍可用，例如 `python 'train&test/mnist-train.py' --help`。所有相对路径按当前工作目录解析。

## 如何读懂卷积梯度

从 [Conv.forward 和 Conv.backward](mynn/layer/conv.py) 开始。输入按 NCHW 排列。卷积核、步长、填充和空洞率既可以是整数，也可以是高宽二元组。

```python
from mynn.backend import cp
from mynn.layer import Conv

layer = Conv(1, 3, kernel=3, stride=2, padding=1)
x = cp.ones((2, 1, 32, 32), dtype=cp.float32)
y = layer(x)
dx = layer.backward(cp.ones_like(y))
print(y.shape, dx.shape, layer.grads["W"].shape)
# (2, 3, 16, 16) (2, 1, 32, 32) (3, 1, 3, 3)
```

把每个滑动窗口展成矩阵 P 的一行，每个卷积核展成 W 的一行。记上游梯度为 G。

| 计算 | 矩阵表达式 |
| --- | --- |
| 前向 | `Y = P @ W.T + b` |
| 权重梯度 | `dW = G.T @ P` |
| 偏置梯度 | `db = G.sum(axis=0)` |
| 窗口梯度 | `dP = G @ W` |

最后一步把 dP 加回原图。第 i 个窗口中第 u 个元素来自 `i * stride + u * dilation`，反向时就写回这个位置。重叠窗口共享的像素收到多份梯度，未覆盖的位置保留零。以缓存的输入形状分配梯度，就不用从向下取整后的输出尺寸猜测输入大小。

### 算法选择与内存开销

默认的 `Conv(..., algorithm="auto")` 根据窗口重叠、步长、通道数和输出大小做确定性选择。两种算法的外部输入、输出和权重形状一致。

- `rows` 把一个窗口的所有通道排成一行，按上表计算。适合通道多、输出空间较小的层。
- `columns` 把每个偏移对应的整张特征图排成一行，直接计算 `Y.T = W @ P.T`。适合滑动密集的宽特征图。
- 1×1 卷积直接取采样点。若卷积窗口恰好无重叠地铺满输入且无需分块，梯度只需重排。其余情况按索引累加，包含跨分块的重叠区域。
- 训练时，每层默认最多保留 16 MiB 展开的窗口供反向复用。超过上限就保留窗口视图并在反向重新展开。设 `cache_bytes=0` 可关闭复用。评估时始终保留视图，因此 `train=False` 后仍可求输入梯度。
- 大窗口矩阵按批次和输出行分块。默认 `tile_bytes=32 << 20` 是单个展开矩阵的目标大小，最小单位为单张图的一行输出。还需为输入、输出、权重、梯度和矩阵乘法的临时结果预留空间。各层缓存开销会累加。

长时间训练可选 `--tune-conv`，或在创建模型后调用 `model.tune_convolutions()`。每层在第一次训练和第一次评估时分别计时。训练比较前向和反向总耗时，评估只比较前向。两种方案各预热一次、交替测量五次，另一种方案的中位耗时至少低 5% 才替换默认值。校准在临时层上执行，不更新模型参数。批次形状或精度发生变化时回到默认规则。选择结果只在当前模型实例中生效，短任务一般无需开启。

```bash
python -m mynn.cli train mnist --num_epochs 5 --tune-conv
python -m benchmarks.speed --batch 8 --warmup 3 --repeat 15
python -m benchmarks.speed --scope models --tune-conv
python -m benchmarks.speed --scope inputs
```

[基准脚本](benchmarks/speed.py) 无需下载数据。输出首轮耗时、预热后中位数和上下四分位数，单位为毫秒。单层测量前向和反向，整网训练还包含交叉熵和 Adam 更新，评估包含前向与交叉熵。整网使用合成 FP32 批次，不计数据读取和增强。可用 `--scope layers --algorithm rows` 或 `--algorithm columns` 单独比较两种公式。不同算法的浮点累加顺序可能改变末位和后续训练轨迹。

只求输入梯度时可在前向后调用 `model.backward_input(G)`。内置层保留已有参数梯度。卷积直接用 G 和 W 求 dP，省去重新展开 P 和计算 dW、db。内置交叉熵下的 FGSM、BIM、PGD 以及 TRADES 的扰动生成都走这条路径。`--scope inputs` 比较同一模型在评估模式下，前向加完整反传与前向加仅求输入梯度的总耗时。

### 本地基准

对照为已修正梯度的 `2f1efc2`。同一台 Mac 上使用 Python 3.12，默认算法，关闭计时校准。对每种模型、模式分别预热 3 轮，再随机交替运行两个版本。batch 8 测 20 对，batch 64 测 12 对。下表为单步耗时中位数之比（旧版 / 新版），受系统负载影响。尚未在其他机器和 CuPy 上测量。

| NumPy 与矩阵库 | batch | MNIST 训练 | MNIST 评估 | CIFAR-10 训练 | CIFAR-10 评估 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.26.4 / OpenBLAS | 8 | 1.65× | 1.46× | 2.14× | 2.11× |
| 2.5.5 / Accelerate | 8 | 2.19× | 1.60× | 2.65× | 2.98× |
| 2.5.5 / Accelerate | 64 | 2.41× | 1.59× | 2.68× | 2.86× |

NumPy 2.5.5、batch 64 的 CIFAR-10 训练中位耗时从 565.4 ms 降至 210.6 ms。缓存会增加内存占用。单独测这个网络时，每个版本各启 3 个进程，每个进程训练和评估各运行 7 步，进程峰值内存的中位数由 297.5 MiB 增至 308.3 MiB。

## 训练与评估

- MNIST 按 50,000 / 10,000 划分训练和验证，CIFAR-10 按 45,000 / 5,000 划分。官方测试集单独评估。`--limit N` 分别截取每个子集的前 N 张，独立测试命令不带该参数时使用完整测试集。
- 输入像素为 [0, 1]。仅对训练批次做随机增强。可用 `--no-augment`、`--no-shuffle`、`--no-plot` 和 `--no-progress` 分别关闭相关功能。
- 训练脚本按验证准确率选取最佳模型，重新加载后评估测试集。独立测试默认在相应数据集的保存目录中查找最近修改的最佳模型。需要复现实验时建议明确指定路径。
- 评测时调用 `model(x, train=False)`，禁用 Dropout，使用 BatchNorm 的累计统计量。评测按样本数加权，保留最后一个不满批次。
- 每次运行会在 `saved_models/<数据集>/<时间>/` 下生成模型 `best_model.pickle`、配置 `config.json`、训练记录 `metrics.json`、测试结果 `test.json` 和可选的曲线 `training_metrics.png`。模型文件包含结构、参数与 BatchNorm 统计量，不含优化器状态。只加载可信来源的 pickle。
- 使用旧版模型时，如果提示缺少 BatchNorm 统计量，可用训练集重新估计。调用 `model.recalibrate_bn(dataloader(train_set, 64, shuffle=False))`，其中 `dataloader` 从 `mynn.data` 导入。旧文件未记录的历史统计量无法精确恢复。

## 自定义训练

网络结构见 [build_model](mynn/cli.py)，训练循环见 [RunnerM](mynn/runner/runner.py)。传给训练器的数据集是 `(images, labels)`，标签可以是整数或 one-hot。分类器最后一层输出 logits，交叉熵内部计算 log-softmax。

| 训练方式 | 损失函数 | 入口 |
| --- | --- | --- |
| 普通训练 | `CrossEntropy(model)` | `runner.train(train_set, dev_set)` |
| 混合干净和扰动图像 | `CrossEntropy(model)` | `runner.train_with_attack(train_set, dev_set, attack_strategy="pgd")` |
| TRADES | `TRADESLoss(model, beta=6)` | `runner.train_with_trades(train_set, dev_set)` |

混合训练支持 FGSM、BIM、PGD。扰动在 [0, 1] 像素空间内计算。训练器每轮记录的评测指标均来自干净图像，不能直接表示对抗鲁棒性。

## 验证

```bash
MYNN_BACKEND=numpy python -m pytest -q
python -m ruff check mynn tests benchmarks 'train&test'
```

测试无需下载数据。覆盖 [卷积参数组合](tests/test_conv.py)、[梯度与优化器](tests/test_gradients.py)、[模型重载、训练与命令行](tests/test_training.py)。测试中既有 PyTorch 对照，也有独立的残差块有限差分检查。

一次本地 CPU 复现实验使用 Python 3.12、NumPy 2.5.5、PyTorch 2.15.0 和 torchvision 0.29.2。以下命令使用 10,000 张训练图、10,000 张验证图和完整的 10,000 张测试图，本次训练的验证准确率为 96.18%，测试准确率为 96.33%。上一版本（`2f1efc2`）用相同配置训练得到 96.45% 测试准确率，其权重在新版重新评估仍为 96.45%。这两次单独训练不足以判定精度趋势。

```bash
MYNN_BACKEND=numpy python -m mynn.cli train mnist --limit 10000 --batch_size 64 --num_epochs 5 --no-augment --seed 42
```

## 原课程资料

[对抗实验](attack/) · [TRADES 实验](trades_attack_test/) · [历史曲线](curve/) · [原预训练参数](https://drive.google.com/file/d/1AMRUhEXBbhZ8ilb7YllgxNLihNBSQJjK/view?usp=sharing) · [原数据集](https://drive.google.com/file/d/1ITfA8eHALG3yxvHIvCzHZ97Gn_DvEx3r/view?usp=sharing)

这些 notebook 保留了当时的实验和路径设置。新环境建议从上面的命令行入口开始。
