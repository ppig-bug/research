# cnn去噪器，接受带噪动作，扩散步数，观测条件，输出预测噪声
# 输入形状
# 张量：带噪动作 形状(B,Da,T) 每条样本有T(动作时间的长度）步动作，每步Da维
# 扩散步数 形状(B，)  每条样本当前的噪声等级
# 观测条件 （B，To*Do) 把最近To帧的观测展平
# 残差块输出 （B，Cout,T)  提取后的时序特征

# 相关公式---见Push-T.md

import math
import torch
import torch.nn as nn

class SinusoidalPosEmb(nn.Module):
#把扩散步k转换成一个向量,广播让网络知道当前动作有多吵，要如何预测噪声
    def __init__(self, dim):
        super().__init__()
        if dim<4 or dim%2!=0:
            raise ValueError("编码维度必须是大于等于4的偶数") #一半维度放sin，一半维度放cos 大于四是为了防止dim=2,half=1,half-1=0
        self.dim=dim

    def forward(self,timesteps):
# timestep:(B,) 每个样本对应一个扩散步数
        half=self.dim//2
        frequencies = torch.exp(-math.log(10000)* torch.arange(half, device=timesteps.device)/ (half - 1))
        #广播 (B, 1) × (1, half) → (B, half)
        angles=timesteps.float()[:,None]*frequencies[None,:]
        #拼接正弦和余弦，得到（B，dim）
        return torch.cat([angles.sin(),angles.cos()],dim=-1)

class conditionalResidualBlock1D(nn.Module):

    #卷积提取时序特征，用条件生成的scale/bias调制特征

    def __init__(self,in_channels,out_channels,cond_dim):
        super().__init__()

        #卷积沿时间轴滑动
        self.block1=nn.Sequential(
            nn.Conv1d(in_channels,out_channels,kernel_size=5,padding=2),
            nn.GroupNorm(8,out_channels),
            nn.Mish(),
        )

        # 每个输出通道都需要一个scale，bias
        self.cond_encoder=nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim,out_channels*2) #*2是因为一个输出通道控制特征放大和缩小，一个控制平移
        )

        self.block2=nn.Sequential(
                    nn.Conv1d(out_channels,out_channels,kernel_size=5,padding=2),
                    nn.GroupNorm(8,out_channels),
                    nn.Mish(),
                )

# 通道数不一致时候，先用1×1卷积匹配，才能残差相加
        self.residual=(
            nn.Conv1d(in_channels,out_channels,kernel_size=1)
            if in_channels !=out_channels
            else nn.Identity() #原样返回输入
        )

    def forward(self,features,cond):
        #features:(B,Cin,T)   cond:(B,con_dim)

        hidden=self.block1(features)
        # 把（B，2*Cout）切成两个（B，Cout）
        scale,bias=self.cond_encoder(cond).chunk(2,dim=-1)

        #增加时间维，参数在所有时间位置共享，（FiLM调制）

        hidden=scale.unsqueeze(-1)*hidden+bias.unsqueeze(-1)

        hidden=self.block2(hidden)

        return hidden+self.residual(features)

if __name__=="__main__":
    timesteps=torch.randint(0,100,(4,)) #四条样本的扩散步数
    time_encoder=SinusoidalPosEmb(64) #传入编码向量的维度，表示把一个扩散不转换成64个数
    time_features=time_encoder(timesteps) # 传入扩散步数

    obs_features=torch.randn(4,40) #2帧观测，每帧20维
    cond=torch.cat([time_features,obs_features],dim=-1)

    block=conditionalResidualBlock1D(2,64,cond_dim=104)
    noisy_actions=torch.randn(4,2,16) #4条样本，2个动作通道，16个时间步
    output=block(noisy_actions,cond)

    print("时间编码：", time_features.shape)
    print("组合条件：", cond.shape)
    print("残差块输出：", output.shape)

