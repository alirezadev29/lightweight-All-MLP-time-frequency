import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveTFGate(nn.Module):
    """Input-dependent gate between the time and frequency branches (Idea #2).

    A tiny MLP (hidden sizes 16 and 8 by default) reads a fixed-size summary
    of each input window and produces softmax weights over the two domains::

        [alpha_time, alpha_freq] = softmax(MLP(summary(x)))

    The gated reconstruction is the convex combination::

        y_gated = alpha_time * y_time + alpha_freq * y_freq

    so the branch that fits a given window better receives more weight.
    The module adds only a few hundred parameters (no convolution/attention)
    and is fully CPU friendly.
    """

    FEATURE_DIM = 12

    def __init__(self, hidden_1=16, hidden_2=8, temperature=1.0):
        super(AdaptiveTFGate, self).__init__()
        self.fc1 = nn.Linear(self.FEATURE_DIM, int(hidden_1))
        self.fc2 = nn.Linear(int(hidden_1), int(hidden_2))
        self.fc3 = nn.Linear(int(hidden_2), 2)
        self.temperature = float(temperature) if float(temperature) > 0 else 1.0
        # Start close to a neutral 50/50 blend, but keep a small non-zero
        # weight so every layer receives gradients from the first step.
        nn.init.normal_(self.fc3.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc3.bias)

    @staticmethod
    def summary_features(x):
        """Compute fixed-size window summary, ``x``: ``[B, L, M, N]``.

        The window is averaged over channels and local/global offsets to get a
        single signal ``[B, L]``; then 12 cheap time-domain and spectral
        statistics are extracted per window.
        """
        eps = 1e-6
        s = x.mean(dim=(2, 3)).float()               # [B, L]
        mean = s.mean(dim=1, keepdim=True)           # [B, 1]
        centered = s - mean
        var = centered.pow(2).mean(dim=1, keepdim=True)
        std = (var + eps).sqrt()
        mean_abs_dev = centered.abs().mean(dim=1, keepdim=True)
        rms = (s.pow(2).mean(dim=1, keepdim=True) + eps).sqrt()
        skew = centered.pow(3).mean(dim=1, keepdim=True) / (std.pow(3) + eps)
        if s.shape[1] > 1:
            sign_changes = (torch.sign(s[:, 1:]) != torch.sign(s[:, :-1])).float().mean(
                dim=1, keepdim=True)
        else:
            sign_changes = torch.zeros_like(mean)

        spec = torch.fft.rfft(s, dim=1).abs().pow(2)  # [B, F]
        spec_sum = spec.sum(dim=1, keepdim=True) + eps
        prob = spec / spec_sum
        n_freq = max(spec.shape[1], 2)
        entropy = -(prob * (prob + eps).log()).sum(dim=1, keepdim=True) / math.log(n_freq)
        half = spec.shape[1] // 2
        hf_ratio = spec[:, half:].sum(dim=1, keepdim=True) / spec_sum
        dom_freq = spec.argmax(dim=1, keepdim=True).float() / max(spec.shape[1] - 1, 1)
        log_energy = torch.log1p(spec.mean(dim=1, keepdim=True))

        feats = torch.cat([
            mean,
            std,
            s.min(dim=1, keepdim=True).values,
            s.max(dim=1, keepdim=True).values,
            mean_abs_dev,
            rms,
            skew,
            sign_changes,
            log_energy,
            entropy,
            hf_ratio,
            dom_freq,
        ], dim=1)
        return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(self, x):
        feats = self.summary_features(x)
        h = F.relu(self.fc1(feats))
        h = F.relu(self.fc2(h))
        logits = self.fc3(h) / self.temperature
        return F.softmax(logits, dim=-1)  # [B, 2] -> (time, frequency)
