import torch
from torch import nn
from models.XLinear import Model as Official


class AdaptiveFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1), nn.Sigmoid())
        nn.init.normal_(self.net[2].weight, std=0.02)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, t, g):
        stats = torch.cat([v.abs().mean(-1, keepdim=True) for v in (t, g)], -1)
        alpha = self.net(stats)
        self.alpha = alpha.detach()
        return torch.cat([2 * alpha * t, 2 * (1 - alpha) * g], -1)


class Backbone(nn.Module):
    def __init__(self, base, rg, aff):
        super().__init__()
        self.projection = base.projection
        self.global_token = base.global_token
        self.temproal = base.temproal
        self.cross = base.cross
        self.rg = rg
        # Keep the baseline RNG stream for shuffling and dropout.
        with torch.random.fork_rng(devices=[]):
            self.fusion = AdaptiveFusion() if aff else None

    def forward(self, x):
        emb = self.projection(x)
        en = emb[:, -1:, :]
        token = self.global_token.repeat(x.size(0), 1, 1)
        t, u = self.temproal(torch.cat([en, token], -1)).chunk(2, -1)
        if self.rg:
            t = en + t
        v = torch.cat([emb[:, :-1, :], u], 1).transpose(1, 2)
        g = self.cross(v)[:, :, -1:].transpose(1, 2)
        if self.fusion is not None:
            return self.fusion(t, g)
        return torch.cat([t, g], -1)


class Model(Official):
    def __init__(self, configs):
        if configs.features != 'MS':
            raise ValueError('Only MS forecasting is supported')
        super().__init__(configs)
        self.backbone = Backbone(self.backbone, getattr(configs, 'use_residual_gating', False),
                                 getattr(configs, 'use_adaptive_fusion', False))
