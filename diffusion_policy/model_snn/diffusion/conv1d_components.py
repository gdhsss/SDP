import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron, surrogate, layer
from diffusion_policy.model_snn.diffusion.layersnew import LIFSpike

class Upsample1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, LCMT=True, n_groups=8, ):
        super().__init__()
        self.snn_conv = layer.ConvTranspose1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, step_mode="m")
        self.group_norm = layer.GroupNorm(n_groups, out_channels, step_mode="m")
        if LCMT:
            print('------------Using LCMT-------------')
            self.lif_node = LIFSpike(in_channels, 0.5, False)
        else:
            self.lif_node = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",v_threshold=0.5)# backend="cupy")
    def forward(self, x):
        x = self.lif_node(x)
        x = self.snn_conv(x)
        x = self.group_norm(x)
        return x


class Downsample1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, LCMT=True, n_groups=8, ):
        super().__init__()
        self.snn_conv = layer.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, step_mode="m")
        self.group_norm = layer.GroupNorm(n_groups, out_channels, step_mode="m")
        if LCMT:
            print('------------Using LCMT-------------')
            self.lif_node = LIFSpike(in_channels, 0.5, False)
        else:
            self.lif_node = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",v_threshold=0.5)# backend="cupy")
    def forward(self, x):
        x = self.lif_node(x)
        x = self.snn_conv(x)
        x = self.group_norm(x)
        return x
