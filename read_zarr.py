import zarr
import numpy as np

# path = "/media/ariel/gmx/outputs/replay_buffer.zarr"
path = "data/outputs/lift_eval/snn/replay_buffer.zarr"
data = zarr.open(path, mode='r')
print(data.tree())

# ends = (data['meta/episode_ends'][:])
# print(ends)

# actions = (data['meta/episode_ends'][:])
# print(actions)