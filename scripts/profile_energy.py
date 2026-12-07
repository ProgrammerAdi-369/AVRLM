"""A1.5: per-layer energy report for the trained v1 model, SNN vs ANN twin.

Usage:  python scripts/profile_energy.py [--weights snn_weights.pth] [--frames 10]
Writes: results/a1/energy_v1.json  (per-sample = per frame of 8192 points)
"""
import argparse, json, os, sys, time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from avrlm.models import PointwiseSNN
from avrlm.energy import EnergyMeter
from driving_sequence import build_driving_sequence
from scripts.measure_gating import scene_to_tensor


def run(weights, frames, cache):
    model = PointwiseSNN(num_steps=10)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    meter = EnergyMeter(model, cache_static_input=cache)
    rng = np.random.default_rng(0)
    reps = []
    for points, *_ in build_driving_sequence(n_frames=frames, seed=2026):
        norm, _ = scene_to_tensor(points, rng)
        with torch.no_grad():
            model(torch.from_numpy(norm).unsqueeze(0))
        reps.append(meter.report())
    meter.detach()
    # average totals and per-layer numbers over frames
    avg = json.loads(json.dumps(reps[0]))
    for key in avg["totals"]:
        vals = [r["totals"][key] for r in reps]
        if all(isinstance(v, (int, float)) for v in vals):
            avg["totals"][key] = float(np.mean(vals))
    for li, layer in enumerate(avg["layers"]):
        for key, v in layer.items():
            vals = [r["layers"][li][key] for r in reps]
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals):
                layer[key] = float(np.mean(vals))
    return avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "snn_weights.pth"))
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "a1", "energy_v1.json"))
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    out = {"weights": os.path.basename(a.weights), "note": a.note, "frames": a.frames,
           "uncached": run(a.weights, a.frames, False), "layer1_cached": run(a.weights, a.frames, True),
           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    for mode in ("uncached", "layer1_cached"):
        t = out[mode]["totals"]
        print(f"[{mode}] SNN {t['snn_energy_ops_pJ']/1e6:.2f} uJ ops / {t['snn_energy_mem_pJ']/1e6:.2f} uJ +mem | "
              f"ANN {t['ann_energy_ops_pJ']/1e6:.2f} / {t['ann_energy_mem_pJ']/1e6:.2f} uJ | "
              f"SNN/ANN = {t['snn_over_ann_ops']:.2f} (ops), {t['snn_over_ann_mem']:.2f} (+mem)")
    for l in out["uncached"]["layers"]:
        if l.get("break_even_rate") is not None:
            print(f"  {l['layer']}: input firing rate {l['input_firing_rate']:.3f} vs break-even {l['break_even_rate']:.3f}")


if __name__ == "__main__":
    main()
