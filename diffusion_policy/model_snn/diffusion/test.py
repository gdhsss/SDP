import torch
import torch.nn as nn
import torch.nn.functional as F
from utils_quant import ElasticQuantBinarizerUnsigned, act_quant_fn
import math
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
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()

    def forward(self, x):
        x = act_quant_fn(x,AlphaInit(torch.tensor(0.5)),1,True)
        return x

# 实例化模型
model = SimpleModel()

# 创建一些随机输入数据
input_data = torch.rand(1, 20)  # 假设有1个样本，每个样本10个特征s
# 前向传播，测试模型
output = model(input_data)

# 打印输出，查看自定义激活层的效果
print("Input:", input_data)
print("Output:", output)