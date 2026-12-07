"""Backward-compatible shim.

The v1 network now lives in avrlm/models/pointwise.py as PointwiseSNN, an
honest name: it is a per-point spiking MLP, not a PointNet++ (see
docs/v2/SPEC.md, phase A0). `SpikingPointNet` stays importable so the
dashboards, training loop and existing checkpoints keep working.
"""
from avrlm.models.pointwise import PointwiseSNN

SpikingPointNet = PointwiseSNN

__all__ = ["PointwiseSNN", "SpikingPointNet"]
