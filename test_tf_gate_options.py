"""Lightweight checks for the adaptive TF gate options (temperature, balance)."""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.tf_gate import AdaptiveTFGate


def main():
    torch.manual_seed(0)
    x = torch.randn(4, 105, 1, 20)

    # 1) temperature=1 matches the original implementation
    gate = AdaptiveTFGate(16, 8, temperature=1.0)
    feats = gate.summary_features(x)
    h = F.relu(gate.fc1(feats))
    h = F.relu(gate.fc2(h))
    ref = F.softmax(gate.fc3(h), dim=-1)
    out = gate(x)
    assert torch.allclose(out, ref), 'temperature=1 must reproduce original gate'
    assert torch.allclose(out.sum(dim=-1), torch.ones(x.shape[0]), atol=1e-6)
    print('temperature=1 reproduces original gate: OK')

    # 2) higher temperature => weights closer to uniform (compare |p - 0.5|)
    gate_hot = AdaptiveTFGate(16, 8, temperature=10.0)
    gate_hot.load_state_dict(gate.state_dict())
    dev_1 = (out - 0.5).abs().max().item()
    dev_hot = (gate_hot(x) - 0.5).abs().max().item()
    assert dev_hot <= dev_1
    print('temperature=10 softer than temperature=1: max|p-0.5| {:.4f} -> {:.4f}'.format(dev_1, dev_hot))

    # 3) KL-to-uniform regulariser has gradient w.r.t. gate outputs and is 0 at 0.5
    probs = torch.tensor([[0.5, 0.5], [0.8, 0.2]], requires_grad=True)
    kl = (probs * (probs.clamp_min(1e-8).log() + torch.log(torch.tensor(2.0)))).sum(dim=-1)
    assert abs(kl[0].item()) < 1e-7 and kl[1].item() > 0
    kl.mean().backward()
    assert probs.grad is not None and probs.grad.abs().sum().item() > 0
    print('KL(p||Uniform) values:', kl.detach().tolist())
    print('All TF gate option checks passed.')


if __name__ == '__main__':
    main()
