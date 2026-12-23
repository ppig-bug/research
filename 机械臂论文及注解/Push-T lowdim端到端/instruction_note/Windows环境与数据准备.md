# Push-T lowdim：Windows 环境与数据准备



以下命令适用于 **PowerShell**。已经安装好环境、下载好数据后，只需激活环境并进入源码目录，不用重复安装和下载。

```powershell
conda activate dp_pusht
Set-Location -LiteralPath "C:\Users\17783\Desktop\机械臂论文及注解\Push-T lowdim端到端"
```

下面记录首次配置过程，已完成的步骤不必重复执行。

## 1. 创建独立环境

```powershell
conda create -n dp_pusht python=3.10 -y
conda activate dp_pusht
```

检查当前 Python 路径，应包含 `anaconda3\envs\dp_pusht`：

```powershell
python -c "import sys; print(sys.executable)"
```

使用独立环境，避免影响比赛用的 `zlab_tracking`。

## 2. 安装 GPU 版 PyTorch

本机显卡为 RTX 5060 Laptop，驱动支持 CUDA 13.1，可以使用 CUDA 12.8 版 PyTorch。安装官方预编译包通常不需要另外安装 CUDA Toolkit。

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

检查 GPU 运算：

```powershell
python -c "import torch; print(torch.__version__); print('GPU可用:', torch.cuda.is_available()); x=torch.randn(128,128,device='cuda'); print((x @ x).shape)"
```

预期包含 `GPU可用: True` 和 `torch.Size([128, 128])`。

此前实际检查到该环境为 Python 3.10.22、PyTorch 2.11.0+cu128，CUDA 可用；已经安装好后无需重复安装。

## 3. 安装其余依赖

分组执行，每组成功后再运行下一组。`--no-cache-dir` 避开之前 pip 缓存目录写入被拒的问题；使用清华 PyPI 镜像下载。

### 数据读取与计算

```powershell
python -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple numpy==1.26.4 zarr==2.18.2 numcodecs==0.12.1 numba==0.60.0 pandas==2.2.3 scipy==1.13.1
```

### 扩散模型与配置管理

```powershell
python -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple diffusers==0.11.1 huggingface-hub==0.25.2 einops==0.8.0 hydra-core==1.3.2 omegaconf==2.3.0
```

### 仿真、绘图、录像与训练辅助

```powershell
python -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple gym==0.23.1 pymunk==6.6.0 pygame==2.6.1 shapely==1.8.5.post1 opencv-python==4.10.0.84 scikit-image==0.24.0 matplotlib==3.9.4 av==12.3.0 wandb==0.16.6 tqdm==4.67.1 dill==0.3.8 click==8.1.8 threadpoolctl==3.5.0
```

检查依赖冲突：

```powershell
python -m pip check
```

这套版本是为 Windows 和旧源码选择的适配组合，并非原论文环境的逐项复刻。尤其 Gym 从官方 0.21.0 调整为 0.23.1；是否能完成端到端运行，还需通过下面的检查和短训练验证。`pip check` 通过仅代表包依赖声明没有冲突。

## 4. 检查源码导入与仿真环境

先执行本笔记最开头的激活和切换目录命令。

检查数据、训练和评测模块能否导入：

```powershell
python -c "from diffusion_policy.dataset.pusht_dataset import PushTLowdimDataset; from diffusion_policy.workspace.train_diffusion_unet_lowdim_workspace import TrainDiffusionUnetLowdimWorkspace; from diffusion_policy.env_runner.pusht_keypoints_runner import PushTKeypointsRunner; print('数据、训练、评测模块导入成功')"
```

测试环境初始化和执行一步动作：

```powershell
python -c "from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv; env=PushTKeypointsEnv(); obs=env.reset(); print('观测形状:', obs.shape); obs,reward,done,info=env.step(env.action_space.sample()); print('环境运行成功，reward:', reward); env.close()"
```

这两项检查不需要示教数据，也不会启动训练。报错时先解决兼容问题。

## 5. 下载并解压示教数据

官方数据地址：[pusht.zip](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip)。

在源码目录运行：

```powershell
New-Item -ItemType Directory -Force -Path ".\data" | Out-Null
curl.exe -L --fail --retry 3 "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip" -o ".\data\pusht.zip"
```

下载成功后解压：

```powershell
Expand-Archive -LiteralPath ".\data\pusht.zip" -DestinationPath ".\data"
```

如果已下载并解压，不要重复执行，以免覆盖下载文件或遇到同名文件提示。

预期目录结构：

```text
Push-T lowdim端到端/
├── train.py
├── eval.py
├── diffusion_policy/
└── data/
    └── pusht/
        └── pusht_cchi_v7_replay.zarr/
```

检查路径：

```powershell
Test-Path ".\data\pusht\pusht_cchi_v7_replay.zarr"
```

预期返回 `True`。包中即使包含图像，lowdim 数据读取过程只选择关键点、状态和动作字段。

## 6. 检查数据读取、切片及归一化参数计算

```powershell
python -c "from diffusion_policy.dataset.pusht_dataset import PushTLowdimDataset; ds=PushTLowdimDataset(zarr_path='data/pusht/pusht_cchi_v7_replay.zarr', horizon=16, pad_before=1, pad_after=7, val_ratio=0.02, max_train_episodes=90); sample=ds[0]; print('示教总段数:', ds.replay_buffer.n_episodes); print('训练片段数:', len(ds)); print('观测形状:', sample['obs'].shape); print('动作形状:', sample['action'].shape); ds.get_normalizer(); print('数据读取、切片、归一化参数计算成功')"
```

预期单条样本形状：

```text
观测：torch.Size([16, 20])
动作：torch.Size([16, 2])
```

| 数字 | 含义 |
|---|---|
| 16 | 一个训练片段的时间步数，即 horizon |
| 20 | 9 个二维物块关键点的 18 个坐标，加推手二维位置 |
| 2 | 示教动作中的推手二维目标位置 |

`get_normalizer()` 计算归一化参数，这里没有将样本原地归一化。真正的数据归一化在 policy 的 `compute_loss()` 中进行。

## 7. 下一步

确认依赖导入、仿真动作和数据读取检查均通过后，再做短训练：少量 batch → 环境评测 → 保存 checkpoint。短训练用于验证流程，论文结果复现还需要正式训练与对应的评测协议。

## 常见问题

- PowerShell 切换目录使用 `Set-Location` 或 `cd`，不要加 CMD 专用的 `/d`。
- `No module named ...`：先确认已激活 `dp_pusht`，再检查该环境中的依赖。
- 数据路径返回 `False`：检查是否多套了一层文件夹，或是否处于源码根目录。
- GPU 可用但源码报错：可能是旧库接口与新版本不匹配，不能仅通过 GPU 检查判断环境全部就绪。
