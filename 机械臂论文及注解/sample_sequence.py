from pathlib import Path
import numpy as np
import zarr

#当前脚本所在文件夹
root_dir=Path(__file__).resolve().parent.parent
# 数据集路径
data_path=root_dir/'data'/'pusht'/'pusht_cchi_v7_replay.zarr'
# 只读打开
dataset=zarr.open_group(str(data_path),mode="r")

episode_ends=dataset["meta"]["episode_ends"][:]#每段示教的结束索引

episode_idx=0 #第一段示教编号从0开始
horizon=16
start_offset=0 #从这段示教的第0帧开始取

#第一段示教从0开始，其他都是从上一段结束位置开始
episode_start=0 if episode_idx==0 else int(episode_ends[episode_idx-1])
episode_end=int(episode_ends[episode_idx])

start=episode_start+start_offset
end=start+horizon

# 禁止跨越到下一段示教：边界填充后面再实现
if start_offset<0 or end>episode_end:
    raise ValueError("当前示教没有连续的足够帧")

#取出连续关键点，状态，动作
keypoints=dataset["data"]["keypoint"][start:end]
states=dataset["data"]["state"][start:end]
actions=dataset["data"]["action"][start:end]

keypoint_features=keypoints.reshape(horizon,-1) #每帧的关节点展平成一行
agent_positions=states[:,:2] #状态的前两维是下，x，y的位置

#每帧：物体关键点+推手位置
observations=np.concatenate([keypoint_features,agent_positions],axis=1)

print("片段索引：",start,end)
print("观测形状：",observations.shape)
print("动作形状：",actions.shape)
print("第一帧观测：",observations[0])
print("第一帧动作：",actions[0]) #示教中给推手的目标位置



