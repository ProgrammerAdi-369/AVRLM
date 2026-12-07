"""A0.3: does v1's spike gating actually skip any grid work?

Runs the trained PointwiseSNN on N frames of the dashboard's driving sequence
(the same preprocessing as dashboard_driving.py) and reports, per frame:
  - fraction of points whose output spike count is > 0 (these gate the grid)
  - fraction of touched grid cells that GridState recomputed this frame
    (spike_sum > 0, or first sighting) vs. kept from cache
  - firing rate of each spiking layer (lif1, lif2, lif3)

Usage:  python scripts/measure_gating.py [--weights snn_weights.pth] [--frames 50]
Writes: results/a0/gating_v1.json
"""
import argparse, json, os, sys, time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from avrlm.models import PointwiseSNN
from avrlm.energy import EnergyMeter
from driving_sequence import build_driving_sequence
from grid_state import GridState

NUM_POINTS, MAX_RANGE = 8192, 100.0


def scene_to_tensor(points, rng, num_points=NUM_POINTS, max_range=MAX_RANGE):
    """Same sampling/normalisation as dashboard_driving.scene_to_tensor (seeded here)."""
    n = points.shape[0]
    idx = rng.choice(n, num_points, replace=False) if n >= num_points else np.pad(np.arange(n), (0, num_points - n), mode="wrap")
    pts = points[idx]
    norm = np.zeros((4, num_points), dtype=np.float32)
    norm[:3] = np.clip((pts[:, :3] + max_range) / (2.0 * max_range), 0.0, 1.0).T
    norm[3] = pts[:, 3]
    return norm, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "snn_weights.pth"))
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "a0", "gating_v1.json"))
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    torch.manual_seed(0)
    model = PointwiseSNN(num_steps=10)
    model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True))
    model.eval()
    meter = EnergyMeter(model)
    state = GridState()
    rng = np.random.default_rng(0)
    frames = build_driving_sequence(n_frames=a.frames, seed=2026)

    per_frame = []
    for i, (points, _labels, _spk_gt, _pos) in enumerate(frames):
        norm, raw = scene_to_tensor(points, rng)
        with torch.no_grad():
            spk = model(torch.from_numpy(norm).unsqueeze(0))
        total = spk.sum(0)                                  # (1, 3, N)
        preds = total.argmax(1).squeeze(0).numpy()
        spikes = total.sum(1).squeeze(0).numpy()
        cached_before = set(k for k, _ in state.snapshot())
        touched = state.update(raw, preds, spikes)
        recomputed = sum(1 for k, s in touched.items() if s > 0 or k not in cached_before)
        rep = meter.report()
        rates = {l["layer"]: l["output_firing_rate"] for l in rep["layers"] if "output_firing_rate" in l}
        per_frame.append({
            "frame": i,
            "points_with_spikes_frac": float((spikes > 0).mean()),
            "cells_touched": len(touched),
            "cells_recomputed": recomputed,
            "cells_recomputed_frac": recomputed / max(len(touched), 1),
            "cells_new": sum(1 for k in touched if k not in cached_before),
            "firing_rate": rates,
        })

    mean = lambda key: float(np.mean([f[key] for f in per_frame]))
    steady = per_frame[1:]  # frame 0 is a cold start: every cell is new
    out = {
        "weights": os.path.relpath(a.weights, ROOT) if a.weights.startswith(ROOT) else os.path.basename(a.weights),
        "note": a.note,
        "frames": a.frames,
        "summary": {
            "points_with_spikes_frac_mean": mean("points_with_spikes_frac"),
            "cells_recomputed_frac_mean_excl_frame0": float(np.mean([f["cells_recomputed_frac"] for f in steady])),
            "cells_new_frac_mean_excl_frame0": float(np.mean([f["cells_new"] / max(f["cells_touched"], 1) for f in steady])),
            "firing_rate_mean": {k: float(np.mean([f["firing_rate"][k] for f in per_frame])) for k in per_frame[0]["firing_rate"]},
        },
        "per_frame": per_frame,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
