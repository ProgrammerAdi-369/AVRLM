"""Per-layer operation and energy accounting for spiking networks (spec phase A1).

Why this exists: v1's profiler counted only the OUTPUT layer's spikes and
treated every neuron that did not fire as "a MAC avoided". That ignores the
hidden layers (where nearly all the work is), the T timesteps, and the fact
that the first layer receives real-valued input and therefore does full
multiply-accumulates at every timestep. This module counts what actually
happens, layer by layer, and compares it with the matched ANN twin (the same
layers run once, with ReLU instead of LIF).

Counting rules (per forward pass, reported per sample):
  * Synaptic layer (Conv1d / Conv2d / Linear) called T times.
      - Spiking (binary) input - detected as "every value is 0 or 1" on every
        timestep, so an analog input that happens to be all 0/1 is counted as spikes:  AC = sum_t nnz(input_t) * fan_out
        where fan_out = out_channels * kernel_area (1x1 conv: out_channels).
      - Analog input: MAC = sum_t dense_ops(layer)
        dense_ops = in_ch * out_ch * kernel_area * output_positions.
        If `cache_static_input` is set and the input is identical at every
        timestep, the product is computed once: MAC = dense_ops (reported
        separately as a legitimate optimisation).
  * Spiking neuron layer (snntorch Leaky): one membrane update per neuron per
    timestep, counted as one MAC (decay multiply + add).
  * ANN twin: dense_ops once per synaptic layer, all MACs.
  * Memory (simple, documented): one 32-bit weight read per synaptic op
    (MAC or AC) and one membrane read + one write per neuron per timestep.
    The ANN twin gets one weight read per MAC.

Energy constants (45 nm, 32-bit; Horowitz, ISSCC 2014):
  E_MAC = 4.6 pJ, E_AC = 0.9 pJ, E_SRAM32 = 5.0 pJ per 32-bit access to an
  8 KB SRAM (half of the 10 pJ quoted per 64-bit access).

Break-even firing rate for a spiking-input layer (operations + weight reads,
ignoring membrane costs, so the true break-even is lower):
  r* = (E_MAC + E_SRAM) / (T * (E_AC + E_SRAM))
A layer whose measured input firing rate is above r* would be cheaper as an ANN.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn

try:
    import snntorch as snn
    _SPIKING_TYPES = (snn.Leaky,)
except Exception:  # pragma: no cover - snntorch is a hard dependency of the repo
    _SPIKING_TYPES = ()

CONSTANTS = {
    "E_MAC_pJ": 4.6,
    "E_AC_pJ": 0.9,
    "E_SRAM32_pJ": 5.0,
    "source": "Horowitz, 'Computing's Energy Problem', IEEE ISSCC 2014 (45 nm, 32-bit); "
              "SRAM = half of 10 pJ per 64-bit 8 KB SRAM access",
}

_SYNAPTIC_TYPES = (nn.Conv1d, nn.Conv2d, nn.Linear)


def _kernel_area(m: nn.Module) -> int:
    if isinstance(m, nn.Linear):
        return 1
    return int(math.prod(m.kernel_size))


def _in_out(m: nn.Module):
    if isinstance(m, nn.Linear):
        return m.in_features, m.out_features
    return m.in_channels // m.groups, m.out_channels


def _is_binary(x: torch.Tensor) -> bool:
    return bool(((x == 0) | (x == 1)).all())


@dataclass
class _LayerCalls:
    name: str
    kind: str  # "synaptic" or "neuron"
    module: nn.Module
    calls: list = field(default_factory=list)


class EnergyMeter:
    """Attach once to a model; every later forward pass is recorded.

    meter = EnergyMeter(model)          # registers hooks
    out = model(x)                       # normal forward
    report = meter.report()              # per-layer table + totals for that forward
    """

    def __init__(self, model: nn.Module, cache_static_input: bool = False, constants: dict | None = None):
        self.model = model
        self.cache_static_input = cache_static_input
        self.k = dict(CONSTANTS, **(constants or {}))
        self._layers: list[_LayerCalls] = []
        self._handles = []
        self._batch = None
        self._handles.append(model.register_forward_pre_hook(self._on_model_start))
        for name, m in model.named_modules():
            if isinstance(m, _SYNAPTIC_TYPES):
                rec = _LayerCalls(name, "synaptic", m)
                self._layers.append(rec)
                self._handles.append(m.register_forward_hook(self._make_syn_hook(rec)))
            elif _SPIKING_TYPES and isinstance(m, _SPIKING_TYPES):
                rec = _LayerCalls(name, "neuron", m)
                self._layers.append(rec)
                self._handles.append(m.register_forward_hook(self._make_neuron_hook(rec)))

    # ---------------- hooks ----------------
    def _on_model_start(self, _module, args):
        for rec in self._layers:
            rec.calls.clear()
        x = args[0] if args else None
        self._batch = int(x.shape[0]) if isinstance(x, torch.Tensor) and x.dim() > 0 else 1

    def _make_syn_hook(self, rec: _LayerCalls):
        def hook(m, inputs, output):
            x = inputs[0].detach()
            # output[0] is ONE sample: (C_out, L...) for conv, (out_features,) for linear
            out_positions = output[0].numel() // _in_out(m)[1]
            rec.calls.append({
                "nnz": int(torch.count_nonzero(x)),
                "numel": int(x.numel()),
                "binary": _is_binary(x),
                "out_positions": int(out_positions),
                "first_input": x if not rec.calls else None,
                "same_as_first": bool(rec.calls) and torch.equal(x, rec.calls[0]["first_input"]),
            })
        return hook

    def _make_neuron_hook(self, rec: _LayerCalls):
        def hook(m, inputs, output):
            spk = output[0] if isinstance(output, tuple) else output
            spk = spk.detach()
            rec.calls.append({"neurons": int(spk.numel()), "spikes": float(spk.sum())})
        return hook

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # ---------------- report ----------------
    def report(self) -> dict:
        B = max(self._batch or 1, 1)
        k = self.k
        layers = []
        T = max((len(r.calls) for r in self._layers if r.kind == "synaptic"), default=0)
        tot = {"snn_mac": 0.0, "snn_ac": 0.0, "snn_neuron_updates": 0.0, "snn_weight_reads": 0.0,
               "snn_membrane_accesses": 0.0, "ann_mac": 0.0}
        for rec in self._layers:
            if not rec.calls:
                continue
            if rec.kind == "synaptic":
                m = rec.module
                cin, cout = _in_out(m)
                ka = _kernel_area(m)
                c0 = rec.calls[0]
                dense = cin * cout * ka * c0["out_positions"]  # per sample, one timestep
                binary = all(c["binary"] for c in rec.calls)
                static = all(c["same_as_first"] for c in rec.calls[1:]) if len(rec.calls) > 1 else True
                if binary:
                    ac = sum(c["nnz"] for c in rec.calls) * cout * ka / B
                    mac = 0.0
                    rate = sum(c["nnz"] for c in rec.calls) / max(sum(c["numel"] for c in rec.calls), 1)
                else:
                    ac = 0.0
                    mac = dense * (1 if (self.cache_static_input and static) else len(rec.calls))
                    rate = None
                r_star = (k["E_MAC_pJ"] + k["E_SRAM32_pJ"]) / (len(rec.calls) * (k["E_AC_pJ"] + k["E_SRAM32_pJ"]))
                layers.append({
                    "layer": rec.name, "type": type(m).__name__, "timesteps": len(rec.calls),
                    "input": "spikes" if binary else ("analog, static" if static else "analog"),
                    "input_firing_rate": rate, "break_even_rate": r_star if binary else None,
                    "snn_mac": mac, "snn_ac": ac, "ann_mac": dense,
                    "cached_static_input": bool(not binary and self.cache_static_input and static),
                })
                tot["snn_mac"] += mac
                tot["snn_ac"] += ac
                tot["snn_weight_reads"] += mac + ac
                tot["ann_mac"] += dense
            else:
                updates = sum(c["neurons"] for c in rec.calls) / B
                rate = sum(c["spikes"] for c in rec.calls) / max(sum(c["neurons"] for c in rec.calls), 1)
                layers.append({"layer": rec.name, "type": type(rec.module).__name__, "timesteps": len(rec.calls),
                               "neuron_updates": updates, "output_firing_rate": rate})
                tot["snn_neuron_updates"] += updates
                tot["snn_membrane_accesses"] += 2 * updates

        e_snn_ops = (tot["snn_mac"] + tot["snn_neuron_updates"]) * k["E_MAC_pJ"] + tot["snn_ac"] * k["E_AC_pJ"]
        e_snn_mem = e_snn_ops + k["E_SRAM32_pJ"] * (tot["snn_weight_reads"] + tot["snn_membrane_accesses"])
        e_ann_ops = tot["ann_mac"] * k["E_MAC_pJ"]
        e_ann_mem = e_ann_ops + k["E_SRAM32_pJ"] * tot["ann_mac"]
        hidden = [l for l in layers if "output_firing_rate" in l]
        totals = dict(tot, timesteps=T,
                      snn_energy_ops_pJ=e_snn_ops, snn_energy_mem_pJ=e_snn_mem,
                      ann_energy_ops_pJ=e_ann_ops, ann_energy_mem_pJ=e_ann_mem,
                      snn_over_ann_ops=e_snn_ops / e_ann_ops if e_ann_ops else None,
                      snn_over_ann_mem=e_snn_mem / e_ann_mem if e_ann_mem else None,
                      mean_firing_rate=(sum(l["output_firing_rate"] for l in hidden) / len(hidden)) if hidden else None)
        return {"per_sample": True, "batch_size": B, "constants": k, "layers": layers, "totals": totals}
