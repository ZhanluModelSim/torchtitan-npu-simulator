# 软件安装

## 版本配套表

本仓 A5（Ascend 950DT）训练仿真使用下列 CPU Meta 环境。该组合用于捕获图和内存事实，未验证真机训练精度。

| TorchTitan | PyTorch | torch_npu | CANN 950 | Python | Triton Ascend |
| --- | --- | --- | --- | --- | --- |
| 0.3.0 | 2.14.0+cpu | 2.14.0 | 9.3.0-beta.2 | 3.12.x | 3.2.1 |

TorchTitan 0.3.0 是 Python 依赖版本，本仓提供 `torchtitan_npu` 源码。
官方 950 镜像的组件时间戳为 `20261124_173419121`，与上游 A5 测试的 1209 构建有别。
使用仿真器时参阅[训练仿真入口](../../experiments/simulator/README.md)，无需连接物理 NPU。

> [!NOTE]
> 安装所需的 Python 包依赖及版本见 [requirements.txt](../../requirements.txt)

## 源码安装

### 1. 安装依赖的软件

在真机训练环境中，请按设备和官方配套关系准备以下软件。

<table>
  <thead>
    <tr>
      <th>依赖软件</th>
      <th>软件安装指南</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>昇腾 NPU 驱动</td>
      <td rowspan="2">《<a href="https://www.hiascend.com/document/detail/zh/canncommercial/82RC1/softwareinst/instg/instg_0005.html?Mode=PmIns&InstallType=local&OS=Debian&Software=cannToolKit">驱动固件安装指南</a>》</td>
    </tr>
    <tr>
      <td>昇腾 NPU 固件</td>
    </tr>
    <tr>
      <td>Toolkit（开发套件）</td>
      <td rowspan="3">《<a href="https://www.hiascend.com/cann/download?versionId=723&ids=d803%2Ch0501%2Ch0604%2Ch0703">CANN 软件安装指南</a>》</td>
    </tr>
    <tr>
      <td>Kernel（算子包）</td>
    </tr>
    <tr>
      <td>NNAL（Ascend Transformer Boost 加速库）</td>
    </tr>
    <tr>
      <td>PyTorch</td>
      <td rowspan="2">《<a href="https://www.hiascend.com/document/detail/zh/Pytorch/710/configandinstg/instg/insg_0001.html">Ascend Extension for PyTorch 配置与安装</a>》</td>
    </tr>
    <tr>
      <td>torch_npu 插件</td>
    </tr>
  </tbody>
</table>

> 注：安装 NNAL（Ascend Transformer Boost 加速库）前，请先执行 `source /usr/local/Ascend/cann/set_env.sh` 配置 CANN 环境变量。

### 2. 检查编译环境

在已加载 CANN 环境的 Python 3.12 虚拟环境中检查 Python 开发头文件和 C++20 支持。
Triton-Ascend 3.2.1 优先使用 `CC`，需要指定时将它设为 C++ 编译器路径。

```bash
test -f "$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')/Python.h"
cxx="${CC-$(command -v clang++ || command -v g++)}"
printf '#include <span>\nint main(){int a[]={0};return std::span{a}[0];}\n' | "$cxx" -std=c++20 -x c++ -fsyntax-only -
```

### 3. 安装 torchtitan-npu

从当前仓库根目录安装。依赖清单包含 Triton-Ascend 和正式版 torch_npu。

```shell
python3 -m pip install -r requirements.txt
python3 -m pip install -e .
```

### 4. 安装 torchao-npu（可选）

仓库已在 `experiments/torchao-npu/torchao_npu` 中内置 TorchAO-NPU 适配代码，
默认无需单独克隆 `torchao-npu` 仓库。从 torchtitan-npu 仓库根目录执行：

```shell
python3 -m pip install -e ./experiments/torchao-npu
```

该命令以 editable 模式安装仓内 `torchao_npu` 包，并安装其声明的
`torchao==0.17.0` 依赖。

通用训练脚本只透传量化 CLI，
不会自动修改可选依赖路径。具体命令见快速上手中的
[DeepSeek-V4](./quickstart.md#deepseek-v4-torchao-npu-低精度训练) 与
[DeepSeek-V4.1](./quickstart.md#deepseek-v41-torchao-npu-低精度训练) 入口。

## 卸载

```shell
pip uninstall torchtitan_npu
```
