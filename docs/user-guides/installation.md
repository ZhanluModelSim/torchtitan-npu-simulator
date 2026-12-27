# 软件安装

## 版本配套表

torchtitan-npu 支持 Atlas 800T A3 等昇腾训练硬件。软件版本配套表如下：

| torchtitan-npu 版本 | TorchTitan 版本 | PyTorch 版本 | torch_npu 版本 | CANN 版本 | Python 版本 | Triton Ascend |
|---------------------|-----------------|--------------|----------------|-----------|-------------|---------------|
| master | v0.4.0 | 2.15.0+cpu | 2.15.0.dev20261105 | 9.3.0 | Python 3.12.x | 3.2.1 |
| v0.2.2-dev | v0.2.2 | 2.10.0 | 2.10.0 | 9.0.0 | Python 3.11.x | 3.2.1 |

> [!NOTE]
> 安装所需的 Python 包依赖及版本见 [requirements.txt](../../requirements.txt)

## 源码安装

### 1. 安装依赖的软件

先按设备型号安装配套的 NPU 驱动和固件，确认 `npu-smi info` 能列出设备。驱动和固件见[昇腾官方下载页](https://www.hiascend.com/hardware/firmware-drivers/community)。

在 Atlas A3（aarch64）上，使用同一构建的 CANN 9.3.0 软件包。下面是通过 A3 集成测试的 2026-11-25 周包，安装步骤见 [CANN 安装指南](https://www.hiascend.com/cann/download)。

- 开发套件 [`Ascend-cann-toolkit_9.3.0~weekly.20261125.01_linux-aarch64.run`](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20261125000323343/Ascend-cann-toolkit_9.3.0~weekly.20261125.01_linux-aarch64.run)
- A3 算子包 [`Ascend-cann-A3-ops_9.3.0~weekly.20261125.01_linux-aarch64.run`](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20261125000323343/Ascend-cann-A3-ops_9.3.0~weekly.20261125.01_linux-aarch64.run)
- 如需 ATB，请在已加载 CANN 环境的终端安装配套的 NNAL 加速库 [`Ascend-cann-nnal_9.3.0~weekly.20261125.01_linux-aarch64.run`](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20261125000323343/Ascend-cann-nnal_9.3.0~weekly.20261125.01_linux-aarch64.run)

### 2. 下载 torchtitan-npu 源码

```shell
git clone https://gitcode.com/cann/torchtitan-npu.git
cd torchtitan-npu
```

在独立的 Python 3.12 虚拟环境中执行后续命令。

```shell
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. 下载 PyTorch 和 torch-npu daily 包

在 Python 3.12 环境中使用 [2026-11-05.3 daily 包](https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily/master/20261105.3/pytorch_master_py312.tar.gz)。归档包含 aarch64 和 x86_64 wheel，pip 会选择与当前平台匹配的文件。

```shell
TORCH_PACKAGE_DIR=/path/to/pytorch-20261105.3
mkdir -p "$TORCH_PACKAGE_DIR"
curl -fL --retry 3 \
  https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily/master/20261105.3/pytorch_master_py312.tar.gz \
  -o "$TORCH_PACKAGE_DIR/pytorch_master_py312.tar.gz"
tar -xzf "$TORCH_PACKAGE_DIR/pytorch_master_py312.tar.gz" \
  -C "$TORCH_PACKAGE_DIR" --wildcards '*.whl' '*.whl.sha256'
```

### 4. 安装 torchtitan-npu

```shell
python -m pip install --find-links "$TORCH_PACKAGE_DIR" -r requirements.txt
python -m pip install --find-links "$TORCH_PACKAGE_DIR" -e .
python -I -m pip check
```

`-I` 检查当前虚拟环境的依赖，即使终端已通过 `PYTHONPATH` 加载 CANN 的 Python 工具包，也能单独核对本次安装。

启动训练前，加载 CANN 环境。以下命令使用默认路径，自定义安装时将 `ASCEND_SET_ENV_PATH` 设为实际的 `set_env.sh` 路径。

```shell
export ASCEND_SET_ENV_PATH=/usr/local/Ascend/cann/set_env.sh
source "$ASCEND_SET_ENV_PATH"
```

### 5. 安装 torchao-npu（可选）

仓库已在 `experiments/torchao-npu/torchao_npu` 中内置 TorchAO-NPU 适配代码，
默认无需单独克隆 `torchao-npu` 仓库。从 torchtitan-npu 仓库根目录执行：

```shell
python3 -m pip install -e ./experiments/torchao-npu
```

该命令以 editable 模式安装仓内 `torchao_npu` 包，并安装其声明的
`torchao==0.17.0` 依赖。

不安装适配包时，也可以将源码的父目录加入 `PYTHONPATH`：

```shell
python3 -m pip install torchao==0.17.0
export PYTHONPATH="/path/to/custom/parent${PYTHONPATH:+:${PYTHONPATH}}"
```

`/path/to/custom/parent` 必须直接包含 `torchao_npu/__init__.py`。使用仓内源码时，可将其
替换为 `<torchtitan-npu>/experiments/torchao-npu`。通用训练脚本不会自动修改可选依赖路径。
当前训练参数在 Python recipe 中设置，见[快速上手](./quickstart.md)和
[Python 配置指南](../developer_guides/python_recipes.md)。量化配置含义及历史支持记录见
[低精度训练](../feature_guides/low_precision_training.md)。

## PyPI 安装

TorchTitan 0.4.0 由 `requirements.txt` 安装。本指南对应的 NPU 插件按[源码安装](#源码安装)部署。已发布的插件版本见 [PyPI 发布记录](https://pypi.org/project/torchtitan-npu/#history)。

## 卸载

```shell
python -m pip uninstall torchtitan-npu
```
