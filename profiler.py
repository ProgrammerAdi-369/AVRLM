"""EdgeProfiler: dashboard-facing wrapper around avrlm/energy.py (spec phase A1).

v1 estimated energy from the OUTPUT layer's spikes only and counted every
silent neuron as "a MAC avoided". That overstated the saving: it ignored the
hidden layers, the T timesteps, the first layer's real-valued MACs and
memory traffic. This version measures every layer of the attached model and
compares it with the matched ANN twin.

Usage (unchanged call, one extra line after the model is built):
    profiler = EdgeProfiler()
    profiler.attach(model)                        # NEW: once, after loading weights
    spk_rec = model(inputs)
    perf = profiler.evaluate_efficiency(spk_rec, elapsed, batch_size)

Keys returned (v1 keys kept so the dashboards keep working, with honest meanings):
    fps, latency_sec
    sparsity_pct       100 * (1 - mean firing rate of the spiking layers)
    ac_ops             SNN accumulate operations per sample
    mac_ops            SNN multiply-accumulates per sample (first layer + membrane updates)
    ann_mac_ops        MACs of the ANN twin per sample
    mac_ops_avoided    ann_mac_ops - mac_ops (may be negative: kept for v1 callers)
    snn_energy_pj, ann_energy_pj          operations only
    snn_energy_mem_pj, ann_energy_mem_pj  operations + memory accesses
    energy_saved_pj    ann_energy_mem_pj - snn_energy_mem_pj  (NEGATIVE = the SNN costs more)
    report             full per-layer report from avrlm.energy
"""
import time
import warnings

from avrlm.energy import EnergyMeter, CONSTANTS


class EdgeProfiler:
    def __init__(self, model=None, cache_static_input=False):
        self.MAC_ENERGY_PJ = CONSTANTS["E_MAC_pJ"]
        self.AC_ENERGY_PJ = CONSTANTS["E_AC_pJ"]
        self.meter = None
        if model is not None:
            self.attach(model, cache_static_input)

    def attach(self, model, cache_static_input=False):
        if self.meter is not None:
            self.meter.detach()
        self.meter = EnergyMeter(model, cache_static_input=cache_static_input)
        return self

    def evaluate_efficiency(self, spk_rec, process_time, batch_size):
        fps = batch_size / process_time if process_time > 0 else float("inf")
        if self.meter is None:
            warnings.warn("EdgeProfiler.attach(model) was never called: energy figures are "
                          "unavailable (v1's output-layer estimate was removed as misleading).")
            return {"fps": fps, "latency_sec": process_time, "sparsity_pct": float("nan"),
                    "ac_ops": float("nan"), "mac_ops": float("nan"), "ann_mac_ops": float("nan"),
                    "mac_ops_avoided": float("nan"), "energy_saved_pj": float("nan"),
                    "snn_energy_pj": float("nan"), "ann_energy_pj": float("nan"),
                    "snn_energy_mem_pj": float("nan"), "ann_energy_mem_pj": float("nan"), "report": None}
        rep = self.meter.report()
        t = rep["totals"]
        snn_mac = t["snn_mac"] + t["snn_neuron_updates"]
        rate = t["mean_firing_rate"] or 0.0
        return {
            "fps": fps,
            "latency_sec": process_time,
            "sparsity_pct": 100.0 * (1.0 - rate),
            "ac_ops": t["snn_ac"],
            "mac_ops": snn_mac,
            "ann_mac_ops": t["ann_mac"],
            "mac_ops_avoided": t["ann_mac"] - snn_mac,
            "snn_energy_pj": t["snn_energy_ops_pJ"],
            "ann_energy_pj": t["ann_energy_ops_pJ"],
            "snn_energy_mem_pj": t["snn_energy_mem_pJ"],
            "ann_energy_mem_pj": t["ann_energy_mem_pJ"],
            "energy_saved_pj": t["ann_energy_mem_pJ"] - t["snn_energy_mem_pJ"],
            "hidden_firing_rate": rate,
            "report": rep,
        }

    def print_report(self, metrics, epoch):
        print("=" * 56)
        print(f"EDGE PROFILER REPORT | EPOCH {epoch}  (per sample)")
        print("=" * 56)
        print(f"Speed      : {metrics['fps']:.2f} FPS | {metrics['latency_sec']:.4f}s latency")
        print(f"Firing     : {100 - metrics['sparsity_pct']:.2f}% mean firing rate of spiking layers")
        print(f"SNN ops    : {metrics['mac_ops']:,.0f} MAC + {metrics['ac_ops']:,.0f} AC")
        print(f"ANN twin   : {metrics['ann_mac_ops']:,.0f} MAC")
        print(f"Energy ops : SNN {metrics['snn_energy_pj']/1e6:.3f} uJ vs ANN {metrics['ann_energy_pj']/1e6:.3f} uJ")
        print(f"Energy +mem: SNN {metrics['snn_energy_mem_pj']/1e6:.3f} uJ vs ANN {metrics['ann_energy_mem_pj']/1e6:.3f} uJ")
        verdict = "SNN cheaper" if metrics["energy_saved_pj"] > 0 else "ANN cheaper"
        print(f"Verdict    : {verdict} by {abs(metrics['energy_saved_pj'])/1e6:.3f} uJ (memory-inclusive)")
        print("=" * 56)
