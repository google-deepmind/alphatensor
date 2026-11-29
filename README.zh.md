# AlphaTensor

**简体中文** | [**English**](README.md)

本仓库为以下学术论文的官方配套代码与数据：

> Fawzi, A. 等人，[《利用强化学习发现更快的矩阵乘法算法》 (Discovering faster matrix multiplication algorithms with reinforcement learning)](https://www.nature.com/articles/s41586-022-05172-4)，
> *Nature* **610** (2022)。

仓库包含 4 个相互独立的子目录：

- `algorithms`：包含由 AlphaTensor 发现的算法（表示为矩阵乘法张量的分解形式），以及用于加载和查看这些分解的 Colab 笔记本。

- `benchmarking`：包含用于在 NVIDIA V100 GPU 上实际测定矩阵乘法算法运行速度的基准测试脚本。

- `nonequivalence`：包含 AlphaTensor 针对同一矩阵乘法问题（4x4 矩阵相乘）所发现的 14,236 种非等价算法，以及用于验证其非等价性的 Colab 笔记本。

- `recombination`：包含用于通过重组较小矩阵乘法张量的分解来分解更大规模矩阵乘法张量的代码。

## 安装指南 (Installation)

- `algorithms`：无需安装。

- `benchmarking`：请参阅该子目录中的 `README`。

- `nonequivalence`：无需安装。

- `recombination`：需要已安装 Python 3 的运行环境。可通过执行以下命令安装所需依赖（`numpy` 和 `absl-py`）：
  `pip3 install -r alphatensor/recombination/requirements.txt`。

## 使用说明 (Usage)

- `algorithms`：可通过以下链接打开笔记本 `explore_factorizations.ipynb`：
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deepmind/alphatensor/blob/master/algorithms/explore_factorizations.ipynb)。
  运行代码时，系统将提示上传包含张量分解数据的文件。请选择压缩 NumPy 文件 `factorizations_r.npz`（包含标准算术下的算法）或 `factorizations_f2.npz`（包含模 2 算术下的算法）。

- `benchmarking`：请参阅子目录中的 `README` 及论文补充材料 D（Supplement D）。

- `nonequivalence`：可通过以下链接打开笔记本 `inspect_factorizations_notebook.ipynb`：
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deepmind/alphatensor/blob/master/nonequivalence/inspect_factorizations_notebook.ipynb)。
  运行代码时，系统将提示上传文件。请选择压缩 NumPy 文件 `alphatensor_14236_factorizations.npz`。程序将上传 AlphaTensor 发现的分解结果，随后计算不变量以证明所有算法彼此均非等价。更多细节请参阅论文补充材料 B（Supplement B）。

- `recombination`：**在包含 `alphatensor` 仓库作为子目录的父目录中**，于命令行执行：`python3 -m alphatensor.recombination.example`。更多细节请参阅论文补充材料 H（Supplement H）。

## 引用本工作 (Citing this work)

如果在研究中使用了本软件包中的代码或数据，请按以下格式引用：

```bibtex
@Article{AlphaTensor2022,
  author  = {Fawzi, Alhussein and Balog, Matej and Huang, Aja and Hubert, Thomas and Romera-Paredes, Bernardino and Barekatain, Mohammadamin and Novikov, Alexander and Ruiz, Francisco J. R. and Schrittwieser, Julian and Swirszcz, Grzegorz and Silver, David and Hassabis, Demis and Kohli, Pushmeet},
  journal = {Nature},
  title   = {Discovering faster matrix multiplication algorithms with reinforcement learning},
  year    = {2022},
  volume  = {610},
  number  = {7930},
  pages   = {47--53},
  doi     = {10.1038/s41586-022-05172-4}
}
```

## 许可协议与免责声明 (License and disclaimer)

Copyright 2022 DeepMind Technologies Limited

所有软件代码均采用 Apache 2.0 许可证（Apache License, Version 2.0）授权；仅在符合 Apache 2.0 许可证条款的前提下使用相关文件。Apache 2.0 许可证全文请参阅：
https://www.apache.org/licenses/LICENSE-2.0

其余所有材料均采用知识共享署名 4.0 国际许可协议（CC-BY）授权。CC-BY 许可协议全文请参阅：
https://creativecommons.org/licenses/by/4.0/legalcode

除非适用法律要求或书面同意，所有依据 Apache 2.0 或 CC-BY 许可证分发的软件与材料均按“原样”（AS IS）提供，不附带任何明示或暗示的担保或条件。关于许可证下的具体权限与限制条款，请参阅对应许可证原文。

本项目并非 Google 官方正式支持的产品。
