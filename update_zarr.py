import zarr
import numpy as np

# 路径
path = "data/outputs/color_eval/sdp/replay_buffer.zarr"

# 以读写模式打开 Zarr 文件
data = zarr.open(path, mode='r+')  # 'r+' 允许读写

# 打印原始结构
print("原始 Zarr 结构:", data.tree())

# 获取原始 episode_ends 数组
episode_ends = data['meta/episode_ends'][:]
print("原始 episode_ends:", episode_ends)

# 删除第2和第4项（索引1和3）
modified_ends = np.delete(episode_ends, [1])
print("修改后的 episode_ends:", modified_ends)

# 删除原数据集（因为不能直接覆盖不同大小的数组）
del data['meta/episode_ends']

# 重新创建 episode_ends 数据集
data['meta'].create_dataset('episode_ends', data=modified_ends)

# data['meta/episode_ends'][3] = 5604

print("修改已保存！")