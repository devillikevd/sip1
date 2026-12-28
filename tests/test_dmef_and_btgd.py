"""Regression tests for D-MEF FP32 AMP stability and bounded-entropy gate diversity."""

import pytest
import torch

from losses import gate_diversity_loss
from models.dmef import DifferentiableMEFHead


def test_btgd_unique_minimum_at_target_entropy():
    w_uniform = torch.full((1, 3, 8, 8), 1.0 / 3.0)
    w_onehot = torch.zeros(1, 3, 8, 8)
    w_onehot[0, 0, :, :3] = 1.0
    w_onehot[0, 1, :, 3:6] = 1.0
    w_onehot[0, 2, :, 6:] = 1.0
    # Balanced non-saturated routing near H ~ 0.50 (strictly between 0 and ln 3)
    w_bal = torch.full((1, 3, 8, 8), 0.10)
    w_bal[0, 0, :, :3] = 0.80
    w_bal[0, 1, :, 3:6] = 0.80
    w_bal[0, 2, :, 6:] = 0.80

    # Unbounded L_gdiv prefers one-hot over balanced
    assert gate_diversity_loss(w_onehot, 0.0) < gate_diversity_loss(w_bal, 0.0)
    # Bounded L_btgd(target=0.55) strictly prefers balanced over both uniform and one-hot
    l_u = gate_diversity_loss(w_uniform, 0.55)
    l_o = gate_diversity_loss(w_onehot, 0.55)
    l_b = gate_diversity_loss(w_bal, 0.55)
    assert l_b < l_u and l_b < l_o


def test_dmef_no_nan_grads_on_flat_black_white():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = DifferentiableMEFHead().to(dev)
    x = torch.rand(2, 3, 64, 64, device=dev)
    x[:, :, :24, :24] = 0.0
    x[:, :, 24:48, 24:48] = 1.0
    p = x.clone().detach().requires_grad_(True)
    with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
        out = head(x, p)
    loss = out.mean()
    loss.backward()
    assert torch.isfinite(out).all()
    assert p.grad is not None and torch.isfinite(p.grad).all()
    for name, param in head.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"

