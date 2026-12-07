"""A1: EdgeProfiler keeps the v1 call and keys the dashboards read, with honest values."""
import math
import torch

from avrlm.models import PointwiseSNN
from profiler import EdgeProfiler

V1_KEYS = {"fps", "latency_sec", "sparsity_pct", "ac_ops", "mac_ops_avoided", "energy_saved_pj"}


def test_attached_profiler_reports_all_layers():
    torch.manual_seed(0)
    m = PointwiseSNN().eval()
    prof = EdgeProfiler().attach(m)
    x = torch.randn(1, 4, 256)
    with torch.no_grad():
        spk = m(x)
    perf = prof.evaluate_efficiency(spk, 0.01, 1)
    assert V1_KEYS <= perf.keys()
    layers = [l["layer"] for l in perf["report"]["layers"]]
    assert {"conv1", "conv2", "conv3", "lif1", "lif2", "lif3"} <= set(layers)
    # the ANN twin of a 4-64-128-3 pointwise net on 256 points
    assert perf["ann_mac_ops"] == (4 * 64 + 64 * 128 + 128 * 3) * 256
    # first layer gets analog input at all 10 steps -> 10x its dense MACs (no caching by default)
    conv1 = next(l for l in perf["report"]["layers"] if l["layer"] == "conv1")
    assert conv1["snn_mac"] == 10 * 4 * 64 * 256
    assert perf["energy_saved_pj"] == perf["ann_energy_mem_pj"] - perf["snn_energy_mem_pj"]


def test_unattached_profiler_returns_nan_not_fake_savings():
    perf = EdgeProfiler().evaluate_efficiency(torch.zeros(10, 1, 3, 8), 0.01, 1)
    assert V1_KEYS <= perf.keys()
    assert math.isnan(perf["energy_saved_pj"])
