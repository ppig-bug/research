# 将sample_sequence的手动截取片段升级成Dataset+DataLoader,让程序自动取片段，训练批次

from pathlib import Path
import numpy as np
import torch #转换成训练用的Tensor
import zarr
from torch.utils.data import Dataset,DataLoader
from .normalizer import MinMaxNormalizer

class PushTDataset(Dataset):
    def __init__(
            self,
            data_path,
            horizon=16,
            split="train",
            val_ratio=0.02,
            seed=42,
            ):
        super().__init__()
        self.horizon=horizon

        if horizon<1:
            raise ValueError("horizon长度必须大于等于1")
        if split not in ("train","val"):
            raise ValueError("split必须是train或者val")
        if not 0<val_ratio<1:
            raise ValueError("val_ratio必须要在0和1之间")
        root=zarr.open_group(str(data_path),mode="r")
        keypoints=root["data"]["keypoint"][:] #加载所有帧的关节点
        states=root["data"]["state"][:]#加载所有帧的状态
        self.actions=root["data"]["action"][:].astype(np.float32)
        episode_ends=root["meta"]["episode_ends"][:].astype(np.int64)#各段示教的结束位置

        self.observations=np.concatenate([keypoints.reshape(len(keypoints),-1),states[:,:2]],axis=-1).astype(np.float32)

        n_episodes=len(episode_ends) #示教总段数

        if n_episodes<2:
            raise ValueError("至少需要两段示教才能划分训练集和测试集")

        # 固定种子，让两次创建数据集的时候得到同一套划分
        rng=np.random.default_rng(seed) #随机数生成器入口
        #随机打乱示教编号
        shuffled_ids=rng.permutation(n_episodes)
        #保证训练集和测试集各有一段示教
        n_val=min(max(1,round(n_episodes*val_ratio)),n_episodes-1)

        val_ids=shuffled_ids[:n_val]
        train_ids=shuffled_ids[n_val:]

        self.episode_ids=train_ids if split=="train" else val_ids


        #整理出每一段示教的开始位置
        episode_starts=np.concatenate(([0],episode_ends[:-1]))

        self.episode_starts=episode_starts
        self.episode_ends=episode_ends

        self.indices=[] #只记录合法片段的起点


        for episode_id in self.episode_ids:
            episode_start=int(episode_starts[episode_id])
            episode_end=int(episode_ends[episode_id]) #示教的结束位置，不包含该位置
            # 片段必须完整落在本段示教内，因此起点最大为 episode_end - horizon
            for start in range(episode_start,episode_end-horizon+1):
                self.indices.append(start) #保存起点


        if not self.indices:
            raise ValueError("horizon 大于所有示教段长度，没有合法片段")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
       start=self.indices[index] #样本编号对应的实际起点
       end=start+self.horizon

       return{
            "obs":torch.from_numpy(self.observations[start:end].copy()),
            "action":torch.from_numpy(self.actions[start:end].copy()),   
       }

    def get_normalization_data(self):
         # 标记当前数据集选中的示教帧
        frame_mask=np.zeros(len(self.actions),dtype=bool)
        for episode_id in self.episode_ids:
            start=int(self.episode_starts[episode_id])
            end=int(self.episode_ends[episode_id])
            frame_mask[start:end]=True

        return{
            "obs":self.observations[frame_mask],
            "action":self.actions[frame_mask]
        }


if __name__=="__main__":
    root_dir=Path(__file__).resolve().parSent #当前脚本所在目录
    data_path=root_dir/"data"/'pusht'/"pusht_cchi_v7_replay.zarr"
    train_dataset=PushTDataset(data_path,split="train")
    val_dataset=PushTDataset(data_path,split="val")
    overlap=set(train_dataset.episode_ids) & set(val_dataset.episode_ids)
    assert not overlap,"训练集和测试集存在示教重叠"


    train_loader=DataLoader(

       train_dataset,
       batch_size=64,
       shuffle=True,
       num_workers=0,
   )

    val_loader=DataLoader(
           val_dataset,
           batch_size=64,
           shuffle=False,
           num_workers=0,
       )

    
    batch=next(iter(train_loader)) #从加载器里面取一批样本

    train_data=train_dataset.get_normalization_data()
    obs_normalizer=MinMaxNormalizer().fit(train_data["obs"])
    action_normalizer=MinMaxNormalizer().fit(train_data["action"])

    normalized_obs=obs_normalizer.normalize(batch["obs"]) #缩放观测
    normalized_action=action_normalizer.normalize(batch["action"]) #缩放观测
    restored_action=action_normalizer.unnormalize(normalized_action)#还原动作
    



    print("训练示教段数：",len(train_dataset.episode_ids))
    print("验证示教段数：",len(val_dataset.episode_ids))
    print("训练片段数：",len(train_dataset))
    print("验证片段数：",len(val_dataset))
    print("训练与验证示教无重叠")
    print("批量观测：",batch["obs"].shape)
    print("批量动作：",batch["action"].shape)
    print("归一化观测形状：", normalized_obs.shape)
    print("归一化动作范围：",normalized_action.min().item(), normalized_action.max().item())
    print("动作还原最大误差：",(restored_action - batch["action"]).abs().max().item())