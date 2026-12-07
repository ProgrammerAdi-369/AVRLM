"""PointwiseSNN: the v1 perception network, named for what it is.

Three 1x1 Conv1d layers (4 -> 64 -> 128 -> 3), each followed by a leaky
integrate-and-fire layer, run over `num_steps` timesteps. A 1x1 convolution
looks at one point at a time, so this is a per-point spiking MLP: it has no
neighbourhood grouping and no global feature (it is NOT a PointNet++).
The same static input is presented at every timestep (direct encoding).

Parameter names are unchanged from v1's SpikingPointNet, so existing
snn_weights.pth checkpoints load without conversion.
"""
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate, utils


class PointwiseSNN(nn.Module):
    def __init__(self, beta=0.9, num_steps=10):
        super().__init__()
        self.num_steps = num_steps
        spike_grad = surrogate.fast_sigmoid()

        self.conv1 = nn.Conv1d(in_channels=4, out_channels=64, kernel_size=1)
        self.lif1 = snn.Leaky(beta=beta, threshold=0.5, spike_grad=spike_grad, init_hidden=True)

        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=1)
        self.lif2 = snn.Leaky(beta=beta, threshold=0.5, spike_grad=spike_grad, init_hidden=True)

        self.conv3 = nn.Conv1d(in_channels=128, out_channels=3, kernel_size=1)
        self.lif3 = snn.Leaky(beta=beta, threshold=0.5, spike_grad=spike_grad, init_hidden=True, output=True)

    def forward(self, x):
        utils.reset(self)  # clear membrane state before each new batch
        spk_rec = []
        for _ in range(self.num_steps):
            s1 = self.lif1(self.conv1(x))
            s2 = self.lif2(self.conv2(s1))
            spk_out, _mem_out = self.lif3(self.conv3(s2))
            spk_rec.append(spk_out)
        return torch.stack(spk_rec)
