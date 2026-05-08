import torch
import torchvision
from torch import nn
# from .sew_resnet import *
# from spikingjelly.activation_based import surrogate, neuron, functional



def get_sew_resnet() -> nn.Module:
#     resnet = spiking_resnet.spiking_resnet18(pretrained=False, spiking_neuron=neuron.IFNode,
#                                                         surrogate_function=surrogate.ATan(), detach_reset=True)
    print("test,test")
    s_resnet18 = sew_resnet18(pretrained=False, spiking_neuron=neuron.IFNode, 
                                                 surrogate_function=surrogate.ATan(), detach_reset=True,
                                         cnf='AND' )
    functional.set_step_mode(s_resnet18, step_mode='m')
    functional.set_backend(s_resnet18, 'cupy', neuron.IFNode)
    print(s_resnet18)
    # print(f'lif_node.backend={s_resnet18.lif_node.backend}')
    return s_resnet18

def get_resnet(name, weights=None, **kwargs):
    """
    name: resnet18, resnet34, resnet50
    weights: "IMAGENET1K_V1", "r3m"
    """
    # load r3m weights
    if (weights == "r3m") or (weights == "R3M"):
        return get_r3m(name=name, **kwargs)

    func = getattr(torchvision.models, name)
    resnet = func(weights=weights, **kwargs)
    resnet.fc = torch.nn.Identity()
    return resnet

def get_r3m(name, **kwargs):
    # name: resnet18, resnet34, resnet50

    import r3m
    r3m.device = 'cpu'
    model = r3m.load_r3m(name)
    r3m_model = model.module
    resnet_model = r3m_model.convnet
    resnet_model = resnet_model.to('cpu')
    return resnet_model
