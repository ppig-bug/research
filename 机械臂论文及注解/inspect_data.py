from pathlib import Path #用于拼接文件路径
import zarr #读取示教的数据

#当前脚本所在文件夹
root_dir=Path(__file__).resolve().parent
# 数据集路径
data_path=root_dir/'data'/'pusht'/'pusht_cchi_v7_replay.zarr'
# 只读打开
dataset=zarr.open_group(str(data_path),mode="r")

# 查看字段名称，数组形状,数据类型
print(dataset.tree())

# 读取每段示教的结束索引，不包含结束位置本身
episode_ends=dataset["meta"]["episode_ends"][:]

print("示教段数",len(episode_ends))
print("总帧数",int(episode_ends[-1]))
print("第一段示教帧数",int(episode_ends[0]))

#查看第一帧对应的观测信息和示教动作
print("第一帧关键点",dataset["data"]["keypoint"][0])
print("第一帧状态",dataset["data"]["state"][0])
print("第一帧动作",dataset["data"]["action"][0])