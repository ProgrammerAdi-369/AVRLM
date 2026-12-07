# AVRLM v2 — Build Spec (Paper A)

**Paper:** *Where to Look Closer: Spike-Driven Variable-Resolution 2.5D LiDAR Mapping for Energy-Constrained Ground Robots*
**Core claims the code must be able to support (or refute — report honestly either way):**

- **C1** A neighbourhood-aware spiking point network (Spiking PointNet++-style set abstraction) segments LiDAR points into *drivable / static obstacle / dynamic* within a few mIoU points of a matched ANN twin.
- **C2** Encoding consecutive, ego-motion-compensated sweeps as ON/OFF occupancy-change events makes the *dynamic* class learnable from spike timing (vs repeating one static frame T times).
- **C3** *Neuromorphic foveation*: using the network's own hidden-layer spike density / membrane uncertainty to choose which 50 cm cells refine to 5 cm gives lower elevation error per byte than the fixed "within 10 m" rule.
- **C4** Spike-gated map updates (recompute a cell only when its region produced events) cut per-frame grid work by a measured fraction with bounded map error.
- **C5** A memory-inclusive per-layer energy model shows where the SNN does and does not beat the ANN (including T and firing-rate break-even curves).

Target layout after v2 (new code in a package; v1 files stay where they are):

```
avrlm/                     # new package
  energy.py                # A1 energy/SynOps profiler
  data/semkitti.py         # A2 SemanticKITTI loader + 3-class remap + poses
  data/offroad.py          # A2 RELLIS-3D (or GOOSE) loader
  data/sweeps.py           # A5 multi-sweep ego-motion compensation + event encoding
  models/pointwise.py      # legacy PointwiseSNN (moved from spiking_model.py, re-exported)
  models/pointnet2_snn.py  # A4 spiking set-abstraction / feature-propagation net
  models/twins.py          # A3 ANN twins (same graph, ReLU instead of LIF)
  mapping/foveation.py     # A6 refinement policies (radius, spike-density, uncertainty)
  mapping/gated_update.py  # A6 spike-gated update wrapper around grid_state.GridState
  train.py, eval.py        # A3 harness (YAML configs, seeds, mIoU)
configs/*.yaml
scripts/launch.py, scripts/make_tables.py, scripts/make_figures.py
results/<phase>/...json    # every number in the paper comes from here
tests/v2/...
```

---

## A0 — Honesty fixes & baseline measurements (≈ 1 session)

Tasks
1. `integration_pipeline.py`: load `snn_weights.pth` (same pattern as `dashboard_driving.py:112`), fail loudly if missing. Remove the stray `sys.path.append(... 'AVRLM')`.
2. Move `SpikingPointNet` to `avrlm/models/pointwise.py` as `PointwiseSNN`; keep `spiking_model.py` as a thin re-export so dashboards still work. Update README/DOCUMENTATION wording ("Spiking PointNet++" → "pointwise spiking MLP (v1)").
3. Script `scripts/measure_gating.py`: run the trained v1 model on 50 synthetic frames; report (a) fraction of points with `spike_sum>0`, (b) fraction of grid cells updated per frame by `GridState`, (c) per-layer firing rates of lif1/lif2/lif3 (forward hooks). Save `results/a0/gating_v1.json`.
4. Add `tests/v2/test_integration_loads_weights.py`.

Acceptance
- `pytest -q` all green (v1 tests + new).
- `results/a0/gating_v1.json` exists with the three measurements.
- HANDOFF states plainly whether v1 gating gates anything (expectation: almost nothing — that is fine, it motivates C4).

## A1 — Energy profiler v2 (`avrlm/energy.py`) (≈ 1 session)

Model-agnostic profiler using forward hooks on `nn.Linear`/`nn.Conv1d`/`nn.Conv2d` and spiking layers.

Per layer, per timestep, record: input non-zero count, input dense size, fan-out, output spikes, neuron count.
- **SNN layer with spiking input:** `SynOps_l = Σ_t nnz(input_t) × fan_out_l` (ACs).
- **SNN layer with analog input** (first layer under direct encoding): `MAC_l = T × in × out` — unless `cache_static_input=True` and the input is identical across t, then `MAC_l = in × out` (this "compute layer-1 once" optimisation is legitimate and must be reported as a separate row).
- **Neuron update cost:** `MAC_neuron = T × N_neurons` (decay multiply + add), reported separately.
- **ANN twin:** `MAC_l = in × out × points` (one pass, no T).
- **Memory term (simple, documented):** per op one 32-bit weight read, plus per neuron per timestep one 32-bit membrane read and one write. `E_mem = accesses × E_SRAM32`, with `E_SRAM32` configurable; default **5.0 pJ** per 32-bit access to an 8 KB SRAM (half of Horowitz ISSCC 2014's 10 pJ per 64-bit access). Print the constant and its source in the JSON. Report energy **with and without** memory.
- Constants (configurable, printed in output): `E_MAC=4.6 pJ`, `E_AC=0.9 pJ` (45 nm, Horowitz ISSCC 2014).
- Output JSON: per-layer table + totals + firing rates + `T` + `break_even_rate` (firing rate at which SNN ops energy = ANN ops energy for that layer).
- Replace `profiler.py` internals with a call into `avrlm/energy.py`; keep its public API for dashboards. Delete the claim "neurons that didn't fire = MACs avoided".

Acceptance
- `tests/v2/test_energy.py`: a hand-built 2-layer toy net with known spike tensors gives exactly the hand-computed SynOps/MACs (write the arithmetic in the test docstring).
- Running on v1 model writes `results/a1/energy_v1.json`; HANDOFF reports SNN vs ANN totals with and without memory and with/without layer-1 caching.

## A2 — Real data loaders (≈ 1–2 sessions, starts long downloads)

User actions (Claude Code must ask the user to do these, not attempt them silently):
- Download **SemanticKITTI** (KITTI odometry velodyne ~80 GB + labels ~180 MB + poses/calib). Register on semantic-kitti.org; licence is CC BY-NC-SA.
- Download **RELLIS-3D** Ouster point clouds + labels (off-road), or **GOOSE** if RELLIS is unavailable.

Tasks
1. `semkitti.py`: read `.bin` + `.label` (lower 16 bits = semantic id), `poses.txt`, `calib.txt`. 3-class remap (put the table in `configs/remap_semkitti.yaml`):
   - drivable(0): road, parking, sidewalk, other-ground, terrain
   - static obstacle(1): building, fence, vegetation, trunk, pole, traffic-sign, other-structure, and **static** car/truck/bicycle/motorcycle/other-vehicle/person/bicyclist/motorcyclist
   - dynamic(2): all `moving-*` classes (252–259)
   - ignore(255): unlabeled, outlier
   Splits: train seq 00–07, 09–10; val seq 08 (standard).
2. `offroad.py`: same interface; remap RELLIS-3D classes in `configs/remap_rellis.yaml` (grass/dirt/asphalt/concrete/mud → drivable; tree/bush/pole/fence/barrier/rubble/log/building → static; person/vehicle → dynamic if moving labels absent: mark as "static-or-dynamic object" and report that dynamic is not separable on RELLIS).
3. Point sampling: crop to 50 m radius, voxel-downsample 0.1 m, random sample N=16384 (configurable), keep indices to project predictions back to all points for mIoU.
4. Class-frequency report: `results/a2/class_stats.json` (the dynamic class will be <1% of points — this matters for loss weighting).

Acceptance
- `tests/v2/test_semkitti_loader.py` on a 2-frame fixture (commit a tiny fixture, not real data).
- `scripts/check_data.py` prints frame counts per split matching the official counts (seq 08 = 4071 frames).

## A3 — Training harness + ANN twin (≈ 2 sessions)

1. `train.py` with YAML configs, seed control, AMP for ANN, gradient clipping, cosine LR, class-weighted CE (weights from A2 stats, sqrt-inverse-frequency default), checkpoint on **val mIoU** (not min-class accuracy).
2. `eval.py`: mIoU, per-class IoU, confusion matrix, latency per frame, energy JSON from A1. Writes `results/a3/<run>.json`.
3. Models: legacy `PointwiseSNN` and its ANN twin (`models/twins.py` builds an ANN from any SNN definition by swapping LIF→ReLU and T→1).
4. Run: PointwiseSNN vs PointwiseANN on SemanticKITTI, 3 seeds each (short schedule is fine — this is the *weak baseline* row).

Acceptance
- Both runs produce JSON; HANDOFF gives mIoU mean±std for both. Expect low dynamic-class IoU for both (pointwise models cannot see motion) — that is the motivation for A4–A5.

## A4 — Spiking PointNet++ backbone (≈ 2–3 sessions)

`models/pointnet2_snn.py`:
- Set abstraction ×3: FPS (use a CUDA or vectorised torch implementation; `torch_cluster` if it installs on the machine, else pure-torch FPS) → ball query (radius 0.5/1.0/2.0 m, K=32) → shared MLP with **LIF after each linear** → max-pool over neighbours (max of spike counts / membrane).
- Feature propagation ×3 (3-NN inverse-distance interpolation + skip + spiking MLP) → per-point head with leaky-integrator readout (non-spiking output membrane, like the BASS detector).
- Spiking PointNet trick (Ren et al., NeurIPS 2023): option to **train with T=1 and infer with T>1**; expose `train_T`, `infer_T`.
- ANN twin via `twins.py`.
- Memory: fit N=16384, batch 2–4 in 8 GB; if not, N=8192 and say so.

Acceptance
- Overfits a 10-frame subset to >90% point accuracy (sanity test, `tests/v2/test_overfit_small.py`, CPU-skippable).
- Full SemanticKITTI run: SNN vs ANN twin mIoU, 3 seeds; energy JSON for both.

## A5 — Temporal event encoding (core novelty C2) (≈ 2 sessions)

`data/sweeps.py`:
1. Take k=4 consecutive sweeps (t-3..t), transform into frame t using poses.
2. Voxelise at 0.2 m; per voxel per sweep occupancy. Events: ON when a voxel becomes occupied vs previous sweep, OFF when it empties. Present sweep j as timestep j (T = k × r, with r sub-steps per sweep, default r=2).
3. Point features at timestep j: (x,y,z,intensity) for points of sweep j **plus** ON/OFF event flags of their voxel. Static-frame baseline = same points repeated T times (current v1 behaviour).
4. Ablation configs: `static_T{1,2,4,8}`, `events_k{2,4}`.

Acceptance
- Unit test: a synthetic moving box produces ON events on its leading edge and OFF on its trailing edge; a static box produces none after the first sweep (with exact poses).
- Results JSON for events vs static; HANDOFF reports **dynamic-class IoU** for both (the key number for C2).

## A6 — Neuromorphic foveation + spike-gated updates (core novelty C3/C4) (≈ 2 sessions)

`mapping/foveation.py` — refinement policies, each returns the set of 50 cm cells to refine to 5 cm under a **fixed budget B** of fine cells (same B for all policies for fairness):
- `radius`: v1 rule (cells within 10 m), truncated to B by distance.
- `spike_density`: rank cells by mean hidden-layer spike count of their points (from the backbone's last SA layer), take top-B.
- `uncertainty`: rank by predictive entropy of the readout (or variance of output membrane across timesteps).
- `hybrid`: always refine ≤ 3 m (safety bubble), fill the rest of B by `uncertainty`.

`mapping/gated_update.py` — wrap `GridState.update()`: a cell recomputes only if (events in its footprint) > τ or it is newly seen or its age > A frames (staleness bound).

Ground truth for map error: build a dense 5 cm elevation map per frame from the **labelled** aggregated scan (accumulate ±5 sweeps with poses); compute per-cell max-elevation RMSE and obstacle-cell F1 over the region within 30 m.

Metrics per policy: elevation RMSE, obstacle F1, fine-cell count, memory bytes (from `handoff.memory_metrics`), cells updated per frame.

Acceptance
- `tests/v2/test_foveation.py`: budget respected; hybrid always contains the safety bubble.
- `results/a6/foveation.json` and `results/a6/gating_curve.json` (τ sweep: fraction of cells updated vs RMSE).

## A7 — Experiment matrix & paper artefacts (≈ 2 sessions, mostly GPU time)

`scripts/make_tables.py` and `scripts/make_figures.py` regenerate **every** table and figure from `results/`.
- Table 1: SemanticKITTI val — PointwiseANN, PointwiseSNN, PN2-ANN, PN2-SNN(static), PN2-SNN(events): mIoU, IoU per class, SynOps, MACs, energy (with/without memory), latency. 3 seeds, mean±std.
- Table 2: RELLIS-3D (or GOOSE) same rows minus events if poses unavailable.
- Table 3: foveation policies at equal budget.
- Fig: T ablation (mIoU and energy vs T); break-even firing-rate plot per layer; gating curve; qualitative map comparison (radius vs uncertainty foveation) on one frame.
- If time: compare against E-3DSNN published SemanticKITTI numbers (cite, don't rerun unless code runs easily).

Acceptance: `python scripts/make_tables.py` regenerates all tables from scratch with no manual numbers.

## A8 — Deployment evidence (optional but strong, ≈ 1–2 sessions)

- Export the PN2-SNN per-point MLP parts via **NIR** (`pip install nir nirtorch`; snnTorch export) and run in **Lava** simulation; report output agreement vs PyTorch on 20 frames. (FPS/ball-query stay on the host CPU — say so.)
- Measure real ANN latency/power on the laptop GPU with `nvidia-smi --query-gpu=power.draw` sampling (context number, clearly labelled as GPU, not neuromorphic).
- ROS 2 node (`ros2/avrlm_node.py`) subscribing to `sensor_msgs/PointCloud2`, publishing `grid_map` — only if the user wants an ICRA/IROS-workshop version.

## A9 — App polish (the showcase) (≈ 2 sessions)

Upgrade the existing PyQt desktop app (`avrlm_radar_app.py` via `engine_adapter.py`) and/or Streamlit dashboards:
1. **Foveation view:** 2D map with 5 cm cells drawn as glowing tiles where the policy refined, colour = reason (safety bubble / uncertainty / spike density). Toggle policies live and watch RMSE + memory counters change.
2. **Honest energy panel:** per-layer bar chart SNN vs ANN (ops energy, memory energy), live firing rates, break-even marker. No "pJ saved" headline without the ANN comparison next to it.
3. **Event view:** ON/OFF voxel events of the last k sweeps overlaid (green/red), so judges *see* why the network knows what moves.
4. **Replay of real SemanticKITTI sequence 08** (not only synthetic), with a "SYNTHETIC / REAL" badge.
5. **Patrol API for Sentinel Command:** `avrlm/patrol_server.py` — FastAPI + WebSocket at `ws://localhost:8765/patrol` streaming JSON frames `{t, pose, cells:[{x,y,res,elev,cls}], objects:[...], energy:{...}, mode:"REAL|SYNTHETIC"}` at ≤10 Hz, and `POST /dispatch {lat, lon, alert_id}` which starts a replay/scenario and tags frames with the alert id. Sentinel Command (separate repo) renders this.

Acceptance: app runs from a clean venv with `README` instructions; patrol server passes `tests/v2/test_patrol_api.py` (schema + rate).
