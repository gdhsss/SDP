import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron, surrogate, layer
from typing import Optional, Any, Union, Callable
from torch import Tensor
from typing import Optional, Tuple
from torch.nn import functional as F
import numpy as np
import math
from diffusion_policy.model_snn.diffusion.layersnew import LIFSpike
from diffusion_policy.model_snn.diffusion.utils_quant import act_quant_fn,ActQuantFn
T_snn = 4
# class preencoder(nn.Module):
#     def __init__(self, n_emb):
#         super().__init__()
#         self.linear1 = nn.Linear(n_emb, 4 * n_emb)
#         self.norm = nn.BatchNorm1d(4 * n_emb)
#         self.act = nn.Mish()
#         self.linear2 = nn.Linear(4 * n_emb, n_emb)
#     def forward(self, x):
#         x = self.linear1(x)
#         x = torch.transpose(x, -1, -2)
#         x = self.norm(x)
#         x = torch.transpose(x, -1, -2)
#         x = self.act(x)
#         x = self.linear2(x)
#         return x

class snnencoder(nn.Module):
    
    def __init__(self, n_emb):
        super().__init__()
        self.linear1 = layer.Linear(n_emb, 4 * n_emb)
        self.norm = layer.GroupNorm(8, 4* n_emb, step_mode="m")
        self.act = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        self.linear2 = layer.Linear(4 * n_emb, n_emb)
    def forward(self, x):
        original_shape = x.shape
        x = x.expand(T_snn, *original_shape)
        x = self.linear1(x)
        x = torch.transpose(x, -1, -2)
        x = self.norm(x)
        x = torch.transpose(x, -1, -2)
        x = self.act(x)
        x = self.linear2(x)
        return x

class Snntransencoder(nn.TransformerEncoderLayer):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
                 layer_norm_eps: float = 1e-5, batch_first: bool = False, norm_first: bool = False,
                 device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super(nn.TransformerEncoderLayer, self).__init__()
        self.self_attn = SSA(d_model, num_heads=nhead)
        # Implementation of Feedforward model
        self.linear1 = MLP(in_features = d_model, hidden_features=dim_feedforward, out_features=d_model)
        # self.dropout = nn.Dropout(dropout)
        # self.linear2 = MLP(dim_feedforward, d_model,)

        self.norm_first = norm_first
        n_groups = 8
        # self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm1 = layer.GroupNorm(n_groups, d_model, step_mode="m")
        # self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm2 = layer.GroupNorm(n_groups, d_model, step_mode="m")
        # self.dropout1 = nn.Dropout(dropout)
        # self.dropout2 = nn.Dropout(dropout)
        self.lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)

        # Legacy string support for activation function.
        if isinstance(activation, str):
            activation = _get_activation_fn(activation)

        # We can't test self.activation in forward() in TorchScript,
        # so stash some information about it instead.
        if activation is F.relu:
            self.activation_relu_or_gelu = 1
        elif activation is F.gelu:
            self.activation_relu_or_gelu = 2
        elif activation is neuron.LIFNode:
            self.activation_relu_or_gelu = 3
        else:
            self.activation_relu_or_gelu = 0
        self.activation = activation

    def forward(self, src: Tensor, src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:

        x = src
        if len(x.shape) == 3:
            original_shape = x.shape
            x = x.expand(T_snn, *original_shape)
        #[4,64,3,256]
        x = torch.transpose(x, -1, -2)
        x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask)
        x = x + self._ff_block(self.norm2(x))
        x = torch.transpose(x, -1, -2)
        return x
    def _sa_block(self, x: Tensor,
                  attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor]) -> Tensor:
        # x = self.self_attn(x, x, x,
        #                    attn_mask=attn_mask,
        #                    key_padding_mask=key_padding_mask,
        #                    need_weights=False)[0]
        x = self.self_attn(x)
        # return self.dropout1(x)
        return x

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        # x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = self.linear1(x)
        # return self.dropout2(x)
        return x


class Snntransdecoder(nn.TransformerDecoderLayer):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
                 layer_norm_eps: float = 1e-5, batch_first: bool = False, norm_first: bool = False,
                 device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super(nn.TransformerDecoderLayer, self).__init__()
        # self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first,
        #                                     **factory_kwargs)
        self.self_attn = SSA(d_model, num_heads=nhead)
        # self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first,
        #                                          **factory_kwargs)
        self.multihead_attn = SMA(d_model, num_heads=nhead)
        # Implementation of Feedforward model
        # self.linear1 = nn.Linear(d_model, dim_feedforward, **factory_kwargs)
        self.linear1 = MLP(in_features = d_model, hidden_features=dim_feedforward, out_features=d_model)
        # self.dropout = nn.Dropout(dropout)
        # self.linear2 = nn.Linear(dim_feedforward, d_model, **factory_kwargs)

        self.norm_first = norm_first
        # self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        # self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        # self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)

        n_groups = 8
        self.norm1 = layer.GroupNorm(n_groups, d_model, step_mode="m")
        self.norm2 = layer.GroupNorm(n_groups, d_model, step_mode="m")
        self.norm3 = layer.GroupNorm(n_groups, d_model, step_mode="m")
        # self.dropout1 = nn.Dropout(dropout)
        # self.dropout2 = nn.Dropout(dropout)
        # self.dropout3 = nn.Dropout(dropout)

        # Legacy string support for activation function.
        if isinstance(activation, str):
            self.activation = _get_activation_fn(activation)
        else:
            self.activation = activation
    def forward(self, tgt: Tensor, memory: Tensor, tgt_mask: Optional[Tensor] = None, memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None, memory_key_padding_mask: Optional[Tensor] = None) -> Tensor:


        x = tgt
        if len(x.shape) == 3:
            original_shape = x.shape
            x = x.expand(T_snn, *original_shape)
        x = torch.transpose(x, -1, -2)
        memory = torch.transpose(memory, -1, -2)
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), tgt_mask, tgt_key_padding_mask)
            x = x + self._mha_block(self.norm2(x), memory, memory_mask, memory_key_padding_mask)
            x = x + self._ff_block(self.norm3(x))
        else:
            x = self.norm1(x + self._sa_block(x, tgt_mask, tgt_key_padding_mask))
            x = self.norm2(x + self._mha_block(x, memory, memory_mask, memory_key_padding_mask))
            x = self.norm3(x + self._ff_block(x))
        x = torch.transpose(x, -1, -2)
        return x


    def _mha_block(self, x: Tensor, mem: Tensor,
                   attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor]) -> Tensor:
        # x = self.multihead_attn(x, mem, mem,
        #                         attn_mask=attn_mask,
        #                         key_padding_mask=key_padding_mask,
        #                         need_weights=False)[0]
        x = self.multihead_attn(x, mem)
        # return self.dropout2(x)
        return x
    def _sa_block(self, x: Tensor,
                attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor]) -> Tensor:
        # x = self.self_attn(x, x, x,
        #                    attn_mask=attn_mask,
        #                    key_padding_mask=key_padding_mask,
        #                    need_weights=False)[0]
        x = self.self_attn(x)
        # return self.dropout1(x)
        return x

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        # x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = self.linear1(x)
        # return self.dropout2(x)
        return x





def _get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    elif activation == 'lifnode':
        return neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
    raise RuntimeError("activation should be relu/gelu/lifnode, not {}".format(activation))



class SSA(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.25

        self.q_conv = layer.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False, step_mode="m")
        # self.q_bn = nn.BatchNorm1d(dim)
        self.q_bn = layer.GroupNorm(8, dim, step_mode="m")
        # self.q_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        self.q_lif = LIFSpike(dim,0.5,False)

        self.k_conv = layer.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False, step_mode="m")
        self.k_bn = layer.GroupNorm(8, dim, step_mode="m")
        # self.k_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        self.k_lif = LIFSpike(dim,0.5,False)

        self.v_conv = layer.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False, step_mode="m")
        self.v_bn = layer.GroupNorm(8, dim, step_mode="m")
        # self.v_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        self.v_lif = LIFSpike(dim,0.5,False)

        # self.attn_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        self.attn_lif = LIFSpike(dim,0.5,False)

        self.proj_conv = layer.Conv1d(dim, dim, kernel_size=1, stride=1, step_mode="m",)
        self.proj_bn = layer.GroupNorm(8, dim, step_mode="m")
        self.before_lif = LIFSpike(dim,0.5,False)

    def forward(self, x):
        # x = torch.transpose(x, -1, -2)
        T, B, C, N = x.shape#4,64,3,256
        x_for_qkv = self.before_lif(x)
        # x_for_qkv = x.flatten(0, 1)
        q_conv_out = self.q_conv(x_for_qkv)
        q_conv_out = self.q_bn(q_conv_out).reshape(T,B,C,N).contiguous()
        q_conv_out = self.q_lif(q_conv_out)
        q = q_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out).reshape(T,B,C,N).contiguous()
        k_conv_out = self.k_lif(k_conv_out)
        k = k_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        v_conv_out = self.v_conv(x_for_qkv)
        v_conv_out = self.v_bn(v_conv_out).reshape(T,B,C,N).contiguous()
        v_conv_out = self.v_lif(v_conv_out)
        v = v_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        attn = (q @ k.transpose(-2, -1))
        # attn = nn.functional.softmax(attn, dim=-1)
        x = (attn @ v) * self.scale

        x = x.transpose(3, 4).reshape(T, B, C, N).contiguous()
        x = self.attn_lif(x)
        # x = x.flatten(0,1)
        # x = self.proj_lif(self.proj_bn(self.proj_conv(x)).reshape(T,B,C,N))
        x = self.proj_bn(self.proj_conv(x)).reshape(T,B,C,N)
        # x = torch.transpose(x, -1, -2)

        return x



class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        self.in_features = in_features
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1_conv = layer.Conv1d(in_features, hidden_features, kernel_size=1, stride=1, step_mode="m",)
        self.fc1_bn = layer.GroupNorm(8, hidden_features, step_mode="m")
        # self.fc1_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        self.fc1_lif = LIFSpike(in_features,0.5,False)

        self.fc2_conv = layer.Conv1d(hidden_features, out_features, kernel_size=1, stride=1, step_mode="m",)
        self.fc2_bn = layer.GroupNorm(8, out_features, step_mode="m")
        # self.fc2_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        self.fc2_lif = LIFSpike(hidden_features,0.5,False)
        self.c_hidden = hidden_features
        self.c_output = out_features
    def forward(self, x):
        # x = torch.transpose(x, -1, -2)
        T,B,C,N = x.shape
        # print(x.shape)#4,64,256,10
        # print(self.in_features)#256
        x = self.fc1_lif(x)
        x = self.fc1_conv(x)
        x = self.fc1_bn(x).reshape(T,B,self.c_hidden,N).contiguous()

        x = self.fc2_lif(x)
        x = self.fc2_conv(x)
        x = self.fc2_bn(x).reshape(T,B,C,N).contiguous()
        # x = torch.transpose(x, -1, -2)
        return x



class SMA(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.25
        print('using SMA')
        self.q_conv = layer.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False, step_mode="m")
        self.q_bn = layer.GroupNorm(8, dim, step_mode="m")
        # self.q_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)#v_reset设为none就会用soft
        self.q_lif = LIFSpike(dim,0.5,False)

        self.k_conv = layer.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False, step_mode="m")
        self.k_bn = layer.GroupNorm(8, dim, step_mode="m")
        # self.k_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        self.k_lif = LIFSpike(dim,0.5,False)

        self.v_conv = layer.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False, step_mode="m")
        self.v_bn = layer.GroupNorm(8, dim, step_mode="m")
        # self.v_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        # self.v_lif = LIFSpike(dim,0.5,False)
        # self.softmax_lif = ActQuantFn(clip_val=AlphaInit(torch.tensor(0.5)),num_bits=1,layerwise=True)

        # self.attn_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        self.attn_lif = LIFSpike(dim,0.5,False)

        self.proj_conv = layer.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False, step_mode="m")
        self.proj_bn = layer.GroupNorm(8, dim, step_mode="m")
        # self.beforex_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        # self.beforey_lif = neuron.LIFNode(surrogate_function=surrogate.ATan(), step_mode="m",)
        self.beforex_lif = LIFSpike(dim,0.5,False)
        self.beforey_lif = LIFSpike(dim,0.5,False)


    def forward(self, x, y):
        # x = torch.transpose(x, -1, -2)
        # y = torch.transpose(y, -1, -2)
        T, B, C, N = x.shape#4,64,256,10
        Ty, By, Cy, Ny = y.shape#4,64,256,3
        x_for_q = self.beforex_lif(x)
        y_for_kv = self.beforey_lif(y)

        q_conv_out = self.q_conv(x_for_q)
        q_conv_out = self.q_bn(q_conv_out).reshape(T,B,C,N).contiguous()
        q_conv_out = self.q_lif(q_conv_out)
        q = q_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()#q[4,64,4,10,64]

        k_conv_out = self.k_conv(y_for_kv)
        k_conv_out = self.k_bn(k_conv_out).reshape(Ty,By,Cy,Ny).contiguous()
        # k_conv_out = self.k_lif(k_conv_out)#4,64,256,3
        k = k_conv_out.transpose(-1, -2).reshape(Ty, By, Ny, self.num_heads, Cy//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        v_conv_out = self.v_conv(y_for_kv)
        v_conv_out = self.v_bn(v_conv_out).reshape(Ty,By,Cy,Ny).contiguous()
        # v_conv_out = self.v_lif(v_conv_out)
        v = v_conv_out.transpose(-1, -2).reshape(Ty, By, Ny, self.num_heads, Cy//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        attn = q @ k.transpose(-2, -1)
        attn = nn.functional.softmax(attn, dim=-1)
        attn = act_quant_fn(attn,AlphaInit(torch.tensor(0.5)),1,True)
        # attn = self.softmax_lif(attn)

        x = (attn @ v) * self.scale

        x = x.transpose(3, 4).reshape(T, B, C, N).contiguous()
        x = self.attn_lif(x)
        # x = x.flatten(0,1)
        # x = self.proj_lif(self.proj_bn(self.proj_conv(x)).reshape(T,B,C,N))
        x = self.proj_bn(self.proj_conv(x)).reshape(T,B,C,N)
        # x = torch.transpose(x, -1, -2)

        return x
    
class AlphaInit(nn.Parameter):
    def __init__(self, tensor):
        super(AlphaInit, self).__new__(nn.Parameter, data=tensor)
        self.initialized = False

    def _initialize(self, init_tensor):
        assert not self.initialized, 'already initialized.'
        self.data.copy_(init_tensor)
        self.initialized = True

    def initialize_wrapper(self, tensor, num_bits, symmetric, init_method='default'):
        Qp = 2 ** (num_bits - 1) - 1 if symmetric else 2 ** (num_bits) - 1
        if Qp == 0:
            Qp = 1.0
        if init_method == 'default':
            init_val = 2 * tensor.abs().mean() / math.sqrt(Qp) if symmetric \
                else 4 * tensor.abs().mean() / math.sqrt(Qp)
        elif init_method == 'uniform':
            init_val = 1./(2*Qp+1) if symmetric else 1./Qp

        self._initialize(init_val)
'''
import numpy as np
import matplotlib.pyplot as plt
attn = attn.detach().cpu().numpy()  

attn_flattened = attn.flatten()

min_val = np.min(attn_flattened)  
max_val = np.max(attn_flattened)

bins = np.arange(min_val, max_val + 0.1, 0.1)

hist, bin_edges = np.histogram(attn_flattened, bins=bins)

plt.hist(attn_flattened, bins=bins, alpha=0.75, color='blue', edgecolor='black')

plt.savefig('tensor_data_distribution.png', format='png', dpi=300)
'''

'''
import numpy as np
import matplotlib.pyplot as plt
arr = attn.detach().cpu().numpy()  

tensor = arr[0,0,:,0,:]

plt.imshow(tensor, cmap='hot', interpolation='nearest')
plt.colorbar()
plt.savefig('heatmap.png', format='png', dpi=300)
'''
