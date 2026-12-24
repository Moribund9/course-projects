# CS5494 Assignment 环境配置说明

本文记录本 Assignment 在 macOS Apple Silicon + VS Code 环境中的配置方法。

## 1. 前置条件

- macOS Apple Silicon（例如 M 系列芯片）
- 已安装 Anaconda 或 Miniconda
- 已安装 VS Code
- VS Code 已安装以下扩展：
  - Python
  - Jupyter
  - Python Debugger

项目目录：

```text
/Users/moribund9/Projects/Topics_in_Generative_AI/Assignment
```

## 2. 创建 Conda 环境

在 Terminal 或 VS Code Terminal 中执行：

```bash
conda create -n cs5494 python=3.11
conda activate cs5494
```

确认当前 Python 来自该环境：

```bash
which python
python --version
```

预期路径类似：

```text
/opt/anaconda3/envs/cs5494/bin/python
Python 3.11.x
```

## 3. 安装依赖

进入 Assignment 目录：

```bash
cd /Users/moribund9/Projects/Topics_in_Generative_AI/Assignment
```

升级基础安装工具：

```bash
python -m pip install --upgrade pip setuptools wheel
```

安装项目依赖：

```bash
python -m pip install -r requirements.txt
```

也可以使用 Conda 配置文件创建同等环境：

```bash
conda env create -f environment.yml
```

如果 `cs5494` 已经存在，使用：

```bash
conda env update -n cs5494 -f environment.yml
```

## 4. 注册 Jupyter Kernel

```bash
python -m ipykernel install --user \
    --name cs5494 \
    --display-name "Python (cs5494)"
```

检查 kernel：

```bash
jupyter kernelspec list
```

应能看到：

```text
cs5494
```

## 5. 在 VS Code 中选择环境

1. 用 VS Code 打开项目目录：

   ```text
   /Users/moribund9/Projects/Topics_in_Generative_AI
   ```

2. 按 `Cmd + Shift + P`。
3. 选择 `Python: Select Interpreter`。
4. 选择：

   ```text
   /opt/anaconda3/envs/cs5494/bin/python
   ```

5. 打开 Notebook 后，在右上角 Kernel 菜单选择：

   ```text
   Python (cs5494)
   ```

## 6. 验证 PyTorch 和 MPS

在 VS Code 中打开一个新的 Terminal，确保提示符前有：

```text
(cs5494)
```

然后执行：

```bash
python -c "import torch; print(torch.__version__); print('MPS built:', torch.backends.mps.is_built()); print('MPS available:', torch.backends.mps.is_available())"
```

Apple Silicon 环境的目标输出是：

```text
MPS built: True
MPS available: True
```

如果当前 VS Code/Conda 内核实际显示 `MPS available: False`，请不要用 `--device mps` 运行；脚本现在会直接报错提醒你切换到正确的 MPS kernel。可以明确使用 `--device cpu`，但卷积式 DCGAN 的 CPU 训练会明显慢于 FVSBN/MADE，请在报告中记录实际使用的设备和运行时间。

进一步测试 MPS 张量：

```bash
python -c "import torch; x=torch.ones((2,2), device='mps'); print(x); print(x @ x)"
```

如果某些算子暂时不支持 MPS，可以在运行脚本前设置 CPU fallback：

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

代码中建议统一使用：

```python
import torch

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
print("Using device:", device)
```

## 7. 验证 MNIST

```bash
python -c "from torchvision import datasets, transforms; d=datasets.MNIST('./data', train=True, download=True, transform=transforms.ToTensor()); print(len(d), d[0][0].shape, d[0][1])"
```

预期类似：

```text
60000 torch.Size([1, 28, 28]) <digit label>
```

二值化 MNIST 可以使用：

```python
from torchvision import transforms

binarized_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: (x > 0.5).float()),
])
```

GAN 使用原始 MNIST 时使用：

```python
original_transform = transforms.ToTensor()
```

## 8. 验证绘图和实验记录

```bash
python -c "import matplotlib, seaborn, tensorboard, tqdm; print('plotting and logging imports: OK')"
```

启动 TensorBoard：

```bash
tensorboard --logdir runs
```

浏览器打开：

```text
http://localhost:6006
```

## 9. Assignment 推荐目录

```text
Assignment/
├── data/
├── notebooks/
├── src/
├── outputs/
│   ├── figures/
│   ├── samples/
│   ├── checkpoints/
│   └── histories/
├── requirements.txt
├── environment.yml
└── docs/
    └── ENVIRONMENT_SETUP.md
```

## 10. 当前配置检查结果

截至本说明编写时：

- Python 3.11：已安装；
- `cs5494` Conda 环境：已创建；
- PyTorch、torchvision：已安装并可导入；
- NumPy、Pandas、SciPy、scikit-learn：已安装；
- Matplotlib、Seaborn：已安装；
- Jupyter、JupyterLab、Notebook、ipykernel：已安装；
- TensorBoard、tqdm、rich、psutil、PyYAML：已安装；
- MNIST 数据：已下载到 `data/MNIST`；
- `requirements.txt` 和 `environment.yml`：已移除本机绝对路径；
- VS Code 交互式终端中已验证 MPS 可用时，应使用 `MPS available: True` 作为最终判断。

如果终端显示的 MPS 结果与 Notebook 不一致，请先在 VS Code 当前选中的 `Python (cs5494)` 环境中重新运行验证命令，并确认 `which python` 指向 `/opt/anaconda3/envs/cs5494/bin/python`。
