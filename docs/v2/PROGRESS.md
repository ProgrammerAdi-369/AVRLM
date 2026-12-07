# AVRLM v2 — PROGRESS (living log; newest entry at the bottom)

Claude Code: read the last two entries at session start; append a HANDOFF block at session end (format in COLLAB_PROTOCOL.md).

## Status board
| Phase | Status | Key result file |
|---|---|---|
| A0 Honesty fixes | DONE (2026-12-07) | results/a0/gating_v1.json |
| A1 Energy profiler v2 | DONE (2026-12-07) | results/a1/energy_v1.json |
| A2 Real data loaders | TODO | results/a2/class_stats.json |
| A3 Harness + ANN twin | TODO | results/a3/ |
| A4 Spiking PointNet++ | TODO | results/a4/ |
| A5 Temporal events | TODO | results/a5/ |
| A6 Foveation + gating | TODO | results/a6/ |
| A7 Tables & figures | TODO | results/tables/ |
| A8 Deployment (opt.) | TODO | results/a8/ |
| A9 App polish | TODO | — |

## Open questions for the paper chat
- (none)

## In progress
- (none)

## Log
### HANDOFF — setup — 2026-12-05
Status: DONE
What changed: build pack added (docs/v2/SPEC.md, docs/v2/PROGRESS.md, CLAUDE.md appendix)
Acceptance: n/a
Key numbers: none yet
Surprises: none
Open questions: none
Next: A0.1 — load trained weights in integration_pipeline.py

### HANDOFF — A0 — 2026-12-07
Status: DONE
What changed:
- avrlm/models/pointwise.py: PointwiseSNN (honest name, identical parameters); spiking_model.py is now a shim (SpikingPointNet = PointwiseSNN).
- integration_pipeline.py: loads snn_weights.pth via load_trained_model(), raises FileNotFoundError if missing; stray sys.path hack removed.
- scripts/measure_gating.py -> results/a0/gating_v1.json (50 frames of the dashboard driving sequence).
- README: "Spiking PointNet++" wording replaced by PointwiseSNN.
- tests/v2/test_integration_loads_weights.py (3 tests).
Acceptance: python -m pytest -q -> 49 passed (41 v1 + 8 v2). results/a0/gating_v1.json exists.
Key numbers (results/a0/gating_v1.json; weights = the user's trained snn_weights.pth, md5 ac4f6b04):
- points with output spikes: 100.0%
- touched cells recomputed per frame (frames 1-49): 100.0%  -> v1 spike gating skips nothing
- firing rates: lif1 0.220, lif2 0.263, lif3 0.375
Surprises: none beyond the expected (gating is a no-op because the 3-unit output layer fires for every point).
Next: A1.

### HANDOFF — A1 — 2026-12-07
Status: DONE
What changed:
- avrlm/energy.py: EnergyMeter (forward hooks): per-layer MACs (analog input, optional static-input caching), ACs (spike input x fan-out), membrane updates, firing rates, break-even rate, memory term (5 pJ per 32-bit SRAM access), ANN-twin MACs.
- profiler.py: EdgeProfiler now wraps EnergyMeter; needs profiler.attach(model). v1 keys kept; energy_saved_pj = ANN - SNN energy incl. memory (can be negative). Unattached profiler returns NaN, never fake savings.
- attach() added in dashboard_driving.py, dashboard_pro.py, engine_adapter.py, synthetic_train_loop_v5.py; dashboard labels now read "Energy vs ANN twin" (negative = SNN costs more); engine_adapter spike_rate = mean hidden firing rate.
- tests/v2/test_energy.py (hand-computed toy net, 3 tests), tests/v2/test_profiler_compat.py (2 tests).
- scripts/profile_energy.py -> results/a1/energy_v1.json.
Acceptance: toy-net counts match hand arithmetic exactly; 49 passed.
Key numbers (results/a1/energy_v1.json; per frame of 8,192 points; same trained weights):
- SNN 310.3 uJ ops / 1354.4 uJ +memory vs ANN twin 332.8 / 694.6 uJ -> SNN/ANN = 0.93 (ops), 1.95 (+mem)
- with layer-1 caching: SNN/ANN = 0.67 (ops), 1.69 (+mem)
- conv2 input firing rate 0.220 vs break-even 0.163; conv3 0.263 vs 0.163 -> both above break-even
Surprises / deviations: the v1 SNN is NOT more efficient than its ANN twin once memory is counted. This is the honest baseline the paper's Table I row "Pointwise SNN (v1)" will show; it motivates A5 (sparse event input) and lower T.
Re-run on your trained weights:  python scripts/measure_gating.py --weights snn_weights.pth  &&  python scripts/profile_energy.py --weights snn_weights.pth
Next: A2 (needs SemanticKITTI download).
