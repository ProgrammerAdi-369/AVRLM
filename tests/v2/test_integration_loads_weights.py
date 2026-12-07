"""A0: the end-to-end pipeline must run on trained weights, never silently on random ones."""
import pytest
import torch

import integration_pipeline as ip
from avrlm.models import PointwiseSNN
from spiking_model import SpikingPointNet


def test_missing_checkpoint_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        ip.load_trained_model(torch.device("cpu"), str(tmp_path / "nope.pth"))


def test_checkpoint_weights_are_loaded(tmp_path):
    torch.manual_seed(0)
    ref = PointwiseSNN()
    path = tmp_path / "w.pth"
    torch.save(ref.state_dict(), path)
    torch.manual_seed(1)  # a fresh model would differ from `ref`
    model = ip.load_trained_model(torch.device("cpu"), str(path))
    for (k, a), (_, b) in zip(ref.state_dict().items(), model.state_dict().items()):
        assert torch.equal(a, b), k
    assert not model.training


def test_v1_name_still_works():
    assert SpikingPointNet is PointwiseSNN
