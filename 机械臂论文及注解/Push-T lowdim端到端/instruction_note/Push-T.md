# push-T前置知识说明

## Noise Schedule 噪声调度

### 公式

$$
f(k)=\cos^2\left(\frac{k/K+s}{1+s}\cdot\frac{\pi}{2}\right),
\qquad s=0.008
$$

$$
\bar{\alpha}_k=\frac{f(k)}{f(0)}
$$

$$
A^k=\sqrt{\bar{\alpha}_k}\,A^0
+\sqrt{1-\bar{\alpha}_k}\,\epsilon,
\qquad \epsilon\sim\mathcal{N}(0,I)
$$

### 平方余弦调度
1. 实现在不同噪声水平下的训练分配，前期保留较多动作结构，中间逐渐破坏，末尾接近纯噪声
2. 对push-T的作用：帮助噪声在不同噪声强度下，学会恢复推T型物体所需要的动作序列


> 论文原代码截取如下：

> 代码来源：https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/schedulers/scheduling_ddpm.py

```python
def betas_for_alpha_bar(num_diffusion_timesteps, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function, which defines the cumulative product of
    (1-beta) over time from t = [0,1].

    Contains a function alpha_bar that takes an argument t and transforms it to the cumulative product of (1-beta) up
    to that part of the diffusion process.


    Args:
        num_diffusion_timesteps (`int`): the number of betas to produce.
        max_beta (`float`): the maximum beta to use; use values lower than 1 to
                     prevent singularities.

    Returns:
        betas (`np.ndarray`): the betas used by the scheduler to step the model outputs
    """

    def alpha_bar(time_step):
        return math.cos((time_step + 0.008) / 1.008 * math.pi / 2) ** 2

    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return torch.tensor(betas, dtype=torch.float32)


```


## 3.4-Accelerating Interence for Real-time Control(实时控制中的推理加速)

>  论文使用DDIM，在训练步数不变的情况下，减少推理的去噪次数

对push-T的作用： 减少从看到物体位置到生成推动动作之间的等待

# 论文中对Push-T介绍

> 导航到论文 5.1 Simulation Environments and datasets

- 任务：用蓝色圆形末端执行器，把灰色 T 形物块推到红色固定目标处，对齐位置和朝向。
- 论文给出来了图像版本和低维关键点版，重点关注低维关键点版
- lowdim版：
1. 接收是2D的9个关键点和推手自身的位置
2. 数据从哪来：人类遥操作示教，模型去学习这种场面人要怎么推，不是靠奖励自己探索
3. 难点： 推不同的部位会产生不同的平移和旋转，所以要选择接触位置

- Push-T指标： 目标区域覆盖率--简单来说就是和目标区域的重合度怎么样
> **论文原文**：“The metric for most tasks is success rate, except for the Push-T task, which uses target area coverage.”
- 实验重复测试：10个检查点，3个随机种子，50个环境初始状态
> **论文原文**：We report results from theaverage of the last 10 checkpoints (saved every 50 epochs) across 3 training seeds and 50 environment initializations

- 论文原文对Push-T的二维目标位置的处理：Normalization归一化
1. 归一化原因：DDPM采样过程中会把预测干净的样本clip到[-1,1] 训练的数据同样要配合这个范围
2. 论文原文定位：附录A 1.Normalization
3. **论文原文**：
> “We leave action dimensions corresponding to rotation representations (e.g.    Quaternion) unchanged.”
说明在动作向量中，用于表示旋转的维度不需要做归一化操作，例如，末端动作写成如下：
```
[x, y, z, qx, qy, qz, qw, gripper]
 └位置┘  └──旋转四元数──┘  └夹爪┘
```
原因：旋转变量之间有几何约束，任意平移缩放会破坏结构。所以不进行归一化操作
4. 大致流程：
```
动作坐标 → 缩放到 [-1,1] → 加噪、训练
随机噪声 → 去噪生成归一化动作 → 还原坐标 → 控制推手

```
5. 代码表示
> 官方代码链接：https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/model/common/normalizer.py

```python
def _normalize(x,params,forward): #x表示动作数据，params表示参数容器，forward=True表示归一化，False表示反归一化
    assert 'scale' in params #检测scale在不在params里面
    if isinstance(x,np.ndarray):# 将numpy数组转换成pytorch张量
        x=torch.from_numpy(x)
    scale=params['scale'] #取出缩放系数
    offset=params['offset'] #取出平移量
    x=x.to(device=scale.device,dtype=scale.dtype)
    src_shape=x.shape# 记住原始形状，便于后续恢复
    x=x.reshape(-1,scale.shape[0]) #数据变成二维表
    if forward:
        x=x*scale+offset
    else:
        x=(x-offset)/scale
    x=x.reshape(src_shape)
    return x

```
- 超参数整理（table7 base-CNN）

| 论文参数 | 实际含义 | 参数设置|
|---|---|---|
| To | observation horizon(看最近的几帧) |2 |
| Ta | action horizon(预测后实际执行几步) | 8 |
| Tp | action predict horizon(一次运行多少步动作) | 16|
| ImgRes | 输入图像规格 | 1 /96/96|
| CropRes | 裁剪后的图像规格 | 1/84/84 |
| D-Params | diffusion network number | 256|
| V-Params | vison encoder number | 22|
| Lr |  |1e-4 |
| Wdecay |   | 1e-6|

6. cnn去噪代码相关公式整理

### 正弦时间步编码

设编码维度为 $d$，其中 $h=d/2$，$i=0,\ldots,h-1$：

$$
\omega_i
=
\exp\left(-\frac{i}{h-1}\ln 10000\right)
$$

$$
e(k)=
\left[
\sin(k\omega_0),\ldots,\sin(k\omega_{h-1}),
\cos(k\omega_0),\ldots,\cos(k\omega_{h-1})
\right]
$$

### 组合观测与时间步条件

$$
c=
\operatorname{Concat}
\left(
e(k),\operatorname{Flatten}(O)
\right)
$$

$$
d_c=d+T_oD_o
$$

### 一维卷积

以下公式对应步长为 1、膨胀率为 1 的情况，越界输入按零填充：（取附近几个时刻的数据，乘上各自权重，再加起来，得到新的特征）

$$
y_{b,o,t}
=
b_o+
\sum_{c=1}^{C_{\mathrm{in}}}
\sum_{j=0}^{K_c-1}
W_{o,c,j}\,x_{b,c,t+j-p}
$$

一般情况下，卷积输出的时间长度为：

$$
T_{\mathrm{out}}
=
\left\lfloor
\frac{
T_{\mathrm{in}}+2p-\delta(K_c-1)-1
}{s}
+1
\right\rfloor
$$

其中，$K_c$ 为卷积核大小，$p$ 为填充，$\delta$ 为膨胀率，$s$ 为步长

本代码中：

$$
K_c=5,\quad p=2,\quad \delta=1,\quad s=1
\quad\Longrightarrow\quad
T_{\mathrm{out}}=T_{\mathrm{in}}
$$

### GroupNorm（将特征分组归一化）

> 每个卷积块 Conv1d → GroupNorm → Mish

对单条样本中的一组特征，设该组元素的数量$m$

$$
\mu_g=\frac{1}{m}\sum_{i=1}^{m}x_i
$$

$$
\sigma_g^2
=
\frac{1}{m}\sum_{i=1}^{m}(x_i-\mu_g)^2
$$

$$
\hat{x}_i
=
\frac{x_i-\mu_g}{\sqrt{\sigma_g^2+\varepsilon}}
$$

$$
y_i=\gamma_i\hat{x}_i+\beta_i
$$

其中 $\gamma$ 和 $\beta$ 是逐通道可学习参数，在时间维共享。

### Mish激活函数

$$
\operatorname{softplus}(x)=\ln(1+e^x)
$$

$$
\operatorname{Mish}(x)
=
x\tanh\left(\operatorname{softplus}(x)\right)
$$

### FiLM条件调制
> 根据条件向量生成逐通道的缩放和平移参数

$$
\left[
\operatorname{scale}(c),
\operatorname{bias}(c)
\right]
=
W_c\operatorname{Mish}(c)+b_c
$$

$$
\tilde{h}_{b,j,t}
=
\operatorname{scale}(c)_{b,j}\,h_{b,j,t}
+
\operatorname{bias}(c)_{b,j}
$$

### 条件残差块（根据cond调整特征 输出的是结合条件后的特征）

$$
h_1=\operatorname{Block}_1(x)
$$

$$
\tilde{h}_1
=
\operatorname{scale}(c)\odot h_1
+
\operatorname{bias}(c)
$$

$$
y=\operatorname{Block}_2(\tilde{h}_1)+R(x)
$$

其中缩放和平移参数沿时间维广播，残差分支为：

$$
R(x)=
\begin{cases}
x, & C_{\mathrm{in}}=C_{\mathrm{out}},\\
\operatorname{Conv1d}_{1\times1}(x),
& C_{\mathrm{in}}\ne C_{\mathrm{out}}.
\end{cases}
$$

