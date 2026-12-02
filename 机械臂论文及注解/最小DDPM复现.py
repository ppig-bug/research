#一个简单的二维ddpm复现代码，目的：熟悉前向反向流程
import math 
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pylab as plt

torch.manual_seed(0)
device='cuda' if torch.cuda.is_available() else 'cpu'

K=200 #扩散总步数
DIM=2
B=256 #每个batch的样本数
S=3.0 #数据缩放，避免被clip消掉

class DDPM:#这里让变量名与论文的对应
    def __init__(self,K=K):
        self.K=K
        self.betas=torch.linspace(1e-4,0.05,K,device=device)
        self.alphas=1-self.betas #α_k=1-β_k
        self.abars=torch.cumprod(self.alphas,dim=0) #ᾱ_k=连乘 α

    # α(k)=1/sqrt(alpha_k)
    def alpha(self,k):#注意这个和调度里面的α_k不一样
        return 1.0/self.alphas[k-1].sqrt()#这里注意k要从1开始，所以设置成k-1

     #γ(k)=beta_k/sqrt(1-abar_k)
    def gamma(self,k):
        return self.betas[k-1]/(1.0-self.abars[k-1]).sqrt()

     #σ(k)=sqrt((1-abar_{k-1})/(1-abar_k)*beta_k)
    def sigma(self,k):
        abar=self.abars[k-1] #当前步ᾱ_k
        abar_pre=self.abars[k-2] if k>1 else torch.tensor(1.0,device=device) #前一步ᾱ_{k-1}，k取1的时候值取1
        return((1-abar_pre)/(1.0-abar)*self.betas[k-1]).clamp(min=1e-20).sqrt()#这里clamp作用是防除零

    # A_t^k = sqrt(abar_k) * A_t^0 + sqrt(1 - abar_k) * eps^k
    def q_sample(self,A0,k,eps):#前向加噪过程 从干净动作块到第k步带噪动作块
        abar=self.abars[k-1].view(-1,1) #取出ᾱ_k，reshape
        return abar.sqrt()*A0+(1.0-abar).sqrt()*eps #加噪

    #A_t^{k-1}=α(k)(A_t^k-γ(k)eps_hat)+σ(k)z
    @torch.no_grad()
    def p_step(self,A_k,esp_hat,k):#反向走一步
        A_pre=self.alpha(k)*(A_k-self.gamma(k)*esp_hat)#先算均值 α·(A_k - γ·ε̂）
        if k>1:
            A_pre=A_pre+self.sigma(k)*torch.randn_like(A_k)# 均值+σ·z
        return A_pre

    #训练损失DDPM training
    #L =MSE(ε^k,ε_θ(O_t, A_t^0 + ε^k,k))
    def loss(self,model,A0,cond=None):#对应论文中的第二个公式MSE计算损失
        n=A0.shape[0] #当前batch大小
        k=torch.randint(1,self.K+1,(n,),device=device) #注意：这里每个样本独立随机采步数(上界，下界，张量长度，device)
        eps=torch.randn_like(A0)#采样真实噪声
        A_k=self.q_sample(A0,k,eps)#造出带噪动作
        esp_hat=model(A_k,k,cond) #求ε_θ(O_t, A_t^0 + ε^k,k)
        return F.mse_loss(esp_hat,eps)

    @torch.no_grad()
    def sample(self,model,n,dim=DIM,cond=None):
        A_k=torch.randn(n,dim,device=device)#起点是标准纯高斯纯噪声
        for k in range(self.K,0,-1):#沿着反向链走200步，得到更干净的
            kb=torch.full((n,),k,dtype=torch.long,device=device)#把标量k变成每个样本一个的向量;full就是造一个指定的形状，全部填同一个值的张量
            A_k=self.p_step(A_k,model(A_k,kb,cond),k)
        return A_k

class Denoiser(nn.Module):#去噪网络：输入带噪动作和时间步，输出噪声
    def __init__(self, dim=DIM,hidden=256,tdim=32):#输入维度，隐藏层的宽度，时间嵌入的维度
        super().__init__()
        self.tdim=tdim
        self.net=nn.Sequential(
            nn.Linear(dim+tdim,hidden),#输入：动作+时间嵌入
            nn.SiLU(),
            nn.Linear(hidden,hidden),
            nn.SiLU(),
            nn.Linear(hidden,dim),#输出动作维度
        )

    def t_embed(self,k):#把步数k编成向量
        half=self.tdim//2#一半sin一半cos
        f=torch.exp(-math.log(10000)*torch.arange(half,device=k.device)/half) #构造频率
        a=k.float()[:, None] * f[None, :]# 相位 = k × 频率
        return torch.cat([torch.sin(a),torch.cos(a)],dim=-1) #拼接成嵌入

    def forward(self,A_k,k,cond=None):#前向：动作，时间，
            x=[A_k,self.t_embed(k)] #一定要有的两项
            if cond is not None:
                x.append(cond)
            return self.net(torch.cat(x,dim=-1))

def make_double_data(n): #造n个双模态样本,而不是单模态取均值，更加符合真实场景，有多条路可以走
        centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]],device=device) #两个峰
        idx=torch.randint(0,2,(n,),device=device) #随机选峰
        return (centers[idx] + 0.25 * torch.randn(n, DIM, device=device))/S #加噪并缩放

ddpm=DDPM()
model=Denoiser().to(device)
opt=torch.optim.Adam(model.parameters(),lr=1e-3)#优化器

for step in range(5000):
        A0=make_double_data(B) #取一个batch的干净数据
        loss=ddpm.loss(model,A0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if(step+1)%1000==0:
            print(f"step{step+1:4d}  loss{loss.item():.4f}")

#图示对比（看一下模型遇到多解敢不敢挑）
xs=ddpm.sample(model,2000)*S 
real=make_double_data(2000)*S
fig,ax=plt.subplots(1,2,figsize=(8, 4))
ax[0].scatter(real[:,0].cpu(), real[:,1].cpu(),s=5,alpha=0.35)
ax[0].set_title("real")
ax[1].scatter(xs[:,0].cpu(), xs[:,1].cpu(), s=5,alpha=0.35)
ax[1].set_title("generated")
for a in ax:
    a.set_xlim(-3, 3);a.set_ylim(-1.2, 1.2); a.set_aspect("equal")
plt.tight_layout() 
plt.savefig("grid.png", dpi=150)
plt.show() 





    




    

    

