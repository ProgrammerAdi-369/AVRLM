"""A1 acceptance test: the profiler's counts on a hand-built toy network.

Toy network, batch 1, 1 point (L = 1), T = 2 timesteps, same input both steps:
    x = [1.5, 0.0]                                (2 analog input channels)
    conv1: 2 -> 3, weight rows [2,0], [0,0], [2,0], bias 0  -> currents [3, 0, 3]
    lif1:  Leaky(beta=0.5, threshold=1.0)  (snntorch: reset by subtraction)
           step 1: mem = 3 -> spike (channels 0 and 2), channel 1 never spikes
           step 2: mem = 0.5*3 + 3 - 1 = 3.5 -> spike again
           => layer-2 input has 2 spikes per step, 4 in total
    conv2: 3 -> 2, fan-out = 2

Hand arithmetic:
    conv1 (analog input): MAC = T * 2*3 = 12      (cached static input: 6)
    conv2 (spike input):  AC  = 4 spikes * 2 = 8
    lif1 neuron updates:  3 neurons * 2 steps = 6
    ANN twin MACs:        2*3 + 3*2 = 12
    weight reads (SNN):   12 + 8 = 20 ; membrane accesses: 2 * 6 = 12
    energy ops (SNN)  = (12 + 6)*4.6 + 8*0.9 = 82.8 + 7.2 = 90.0 pJ
    energy +mem (SNN) = 90.0 + 5*(20 + 12) = 250.0 pJ
    energy ops (ANN)  = 12*4.6 = 55.2 pJ ; +mem = 55.2 + 5*12 = 115.2 pJ
    conv2 input firing rate = 4 / (3*2) = 2/3 ; break-even r* = (4.6+5)/(2*(0.9+5)) = 0.8136
"""
import pytest
import torch
import torch.nn as nn
import snntorch as snn

from avrlm.energy import EnergyMeter


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(2, 3, 1)
        self.lif1 = snn.Leaky(beta=0.5, threshold=1.0, init_hidden=True)
        self.conv2 = nn.Conv1d(3, 2, 1)
        with torch.no_grad():
            self.conv1.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 0.0], [2.0, 0.0]]).unsqueeze(-1))
            self.conv1.bias.zero_()
            self.conv2.weight.fill_(0.1)
            self.conv2.bias.zero_()

    def forward(self, x):
        self.lif1.reset_hidden()
        out = []
        for _ in range(2):
            out.append(self.conv2(self.lif1(self.conv1(x))))
        return torch.stack(out)


X = torch.tensor([[[1.5], [0.0]]])  # (B=1, C=2, L=1)


def _run(cache):
    net = Toy()
    meter = EnergyMeter(net, cache_static_input=cache)
    with torch.no_grad():
        net(X)
    return meter.report()


def test_counts_uncached():
    r = _run(False)
    by = {l["layer"]: l for l in r["layers"]}
    assert by["conv1"]["snn_mac"] == 12 and by["conv1"]["snn_ac"] == 0
    assert by["conv1"]["input"] == "analog, static"
    assert by["conv2"]["snn_ac"] == 8 and by["conv2"]["snn_mac"] == 0
    assert by["conv2"]["input_firing_rate"] == pytest.approx(2 / 3)
    assert by["conv2"]["break_even_rate"] == pytest.approx(9.6 / 11.8)
    assert by["lif1"]["neuron_updates"] == 6
    t = r["totals"]
    assert t["ann_mac"] == 12
    assert t["snn_energy_ops_pJ"] == pytest.approx(90.0)
    assert t["snn_energy_mem_pJ"] == pytest.approx(250.0)
    assert t["ann_energy_ops_pJ"] == pytest.approx(55.2)
    assert t["ann_energy_mem_pJ"] == pytest.approx(115.2)


def test_static_input_cache():
    r = _run(True)
    by = {l["layer"]: l for l in r["layers"]}
    assert by["conv1"]["snn_mac"] == 6 and by["conv1"]["cached_static_input"]


def test_batch_reported_per_sample():
    net = Toy()
    meter = EnergyMeter(net)
    with torch.no_grad():
        net(X.repeat(4, 1, 1))
    t = meter.report()["totals"]
    assert t["snn_ac"] == 8 and t["snn_mac"] == 12 and t["snn_neuron_updates"] == 6
