"""Глобальные DLinear и N-BEATS с явными вкладами прогноза."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class DLinear(nn.Module):
    def __init__(self, context, horizon=14, kernel=7, **kwargs):
        super().__init__()
        self.kernel = kernel
        self.smooth = nn.Linear(context, horizon)
        self.remainder = nn.Linear(context, horizon)

    def components(self, x):
        k = self.kernel
        m = F.avg_pool1d(F.pad(x[:, None], ((k-1)//2, (k-1)//2), mode='replicate'), k, stride=1)[:, 0]
        return self.smooth(m), self.remainder(x-m)

    def forward(self, x):
        a, b = self.components(x)
        return a+b


class BasisBlock(nn.Module):
    def __init__(self, context, back, future, hidden):
        super().__init__()
        self.register_buffer('back', back)
        self.register_buffer('future', future)
        self.body = nn.Sequential(nn.Linear(context, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.theta_b = nn.Linear(hidden, len(back))
        self.theta_f = nn.Linear(hidden, len(future))

    def forward(self, x):
        z = self.body(x)
        return self.theta_b(z) @ self.back, self.theta_f(z) @ self.future


class NBeats(nn.Module):
    def __init__(self, context, horizon=14, hidden=64, degree=2, blocks=2, **kwargs):
        super().__init__()
        tb = torch.arange(-context, 0, dtype=torch.float32)/horizon
        tf = torch.arange(horizon, dtype=torch.float32)/horizon
        polynomial = lambda t: torch.stack([t**i for i in range(degree+1)])
        # Недельный период известен по train. Без константы в сезонном базисе:
        # средний уровень задаётся полиномиальным стеком.
        fourier = lambda t: torch.stack([f(2*np.pi*k*t*horizon/7) for k in range(1,4) for f in (torch.cos, torch.sin)])
        self.trend = nn.ModuleList([BasisBlock(context, polynomial(tb), polynomial(tf), hidden) for _ in range(blocks)])
        self.season = nn.ModuleList([BasisBlock(context, fourier(tb), fourier(tf), hidden) for _ in range(blocks)])

    def components(self, x):
        totals = []
        residual = x
        for stack in (self.trend, self.season):
            total = 0
            for block in stack:
                back, forecast = block(residual)
                residual = residual-back
                total = total+forecast
            totals.append(total)
        return tuple(totals)

    def forward(self, x):
        a, b = self.components(x)
        return a+b


def make_model(name, params):
    return (DLinear if name == 'DLinear' else NBeats)(**params)
