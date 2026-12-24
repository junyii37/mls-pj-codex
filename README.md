# 机器学习系统期末项目 · mynn

一个从零实现的卷积神经网络框架，用 MNIST 和 CIFAR-10 演示分类、反向传播与对抗训练。卷积、残差块、损失函数和优化器均手写梯度或更新规则。NumPy 负责 CPU 计算，CuPy 可用于 CUDA。训练脚本用 torchvision 读取和增强图像，测试用 PyTorch 的自动微分独立核对梯度。

## 快速开始

在仓库根目录运行。建议使用 Python 3.12。只研究层和优化器时，安装基础包 `python -m pip install -e .` 即可。训练、画图和运行测试需要额外依赖。

```bash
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

实现只在卷积核高宽上使用 Python 循环。矩阵乘法需要临时展开窗口，峰值内存随批量、通道数、输出面积和核面积增长。内存不足时优先减小 `--batch_size`。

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
python -m ruff check mynn tests 'train&test'
```

测试无需下载数据。覆盖 [卷积参数组合](tests/test_conv.py)、[梯度与优化器](tests/test_gradients.py)、[模型重载、训练与命令行](tests/test_training.py)。测试中既有 PyTorch 对照，也有独立的残差块有限差分检查。

一次本地 CPU 复现实验使用 Python 3.12、NumPy 2.5.5、PyTorch 2.15.0 和 torchvision 0.29.2。以下命令使用 10,000 张训练图、10,000 张验证图和完整的 10,000 张测试图，得到验证准确率 96.14%，测试准确率 96.45%。不同环境和随机种子下结果可能有差异。

```bash
MYNN_BACKEND=numpy python -m mynn.cli train mnist --limit 10000 --batch_size 64 --num_epochs 5 --no-augment --seed 42
```

## 原课程资料

[对抗实验](attack/) · [TRADES 实验](trades_attack_test/) · [历史曲线](curve/) · [原预训练参数](https://drive.google.com/file/d/1AMRUhEXBbhZ8ilb7YllgxNLihNBSQJjK/view?usp=sharing) · [原数据集](https://drive.google.com/file/d/1ITfA8eHALG3yxvHIvCzHZ97Gn_DvEx3r/view?usp=sharing)

这些 notebook 保留了当时的实验和路径设置。新环境建议从上面的命令行入口开始。
