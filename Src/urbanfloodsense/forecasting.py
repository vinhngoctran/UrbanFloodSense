"""Sensor depth quantiles from past measurements and future rainfall."""

import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class MonotoneQuantileHead(nn.Module):
    # Ordered quantiles: a free median plus positive cumulative steps below and above it
    def __init__(self, n_quantiles, width):
        super().__init__()
        self.mid = n_quantiles // 2
        self.projection = nn.Linear(width, n_quantiles)

    def forward(self, h):
        raw = self.projection(h)
        median = raw[..., self.mid : self.mid + 1]
        below = torch.cumsum(F.softplus(raw[..., : self.mid]).flip(-1) + 1e-4, -1).flip(
            -1
        )
        above = torch.cumsum(F.softplus(raw[..., self.mid + 1 :]) + 1e-4, -1)
        return torch.cat([median - below, median, median + above], -1)


class SensorForecastNet(nn.Module):
    # One network for all sensors and leads: a Transformer over the past hours (rain and the depth at every sensor),
    # a GRU over the future rain, lead and sensor embeddings, and a monotone quantile head. The median is a change
    # from the last observed depth of the sensor.
    def __init__(
        self,
        sensors,
        history,
        leads,
        quantiles,
        width=64,
        heads=4,
        layers=2,
        dropout=0.1,
    ):
        super().__init__()
        self.sensors, self.leads = sensors, leads
        self.past = nn.Linear(1 + sensors, width)
        self.position = nn.Parameter(0.02 * torch.randn(1, history, width))
        layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pool = nn.Linear(width, 1)
        self.future = nn.GRU(1, width, batch_first=True)
        self.lead = nn.Parameter(0.02 * torch.randn(leads, width))
        self.sensor = nn.Parameter(0.02 * torch.randn(sensors, width))
        self.fuse = nn.Sequential(
            nn.Linear(4 * width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
            nn.GELU(),
        )
        self.head = MonotoneQuantileHead(len(quantiles), width)

    def forward(self, past_rain, past_depth, future_rain):
        # past_rain (B, history), past_depth (B, history, sensors), future_rain (B, leads) -> quantiles (B, sensors, leads, quantiles)
        h = self.encoder(
            self.past(torch.cat([past_rain[..., None], past_depth], -1)) + self.position
        )
        state = (torch.softmax(self.pool(h), dim=1) * h).sum(1)  # (B, d)
        rain_ahead, _ = self.future(
            future_rain[..., None]
        )  # (B, leads, d): rain up to each lead
        b = state.shape[0]
        sensors, leads = self.sensors, self.leads
        z = torch.cat(
            [
                state[:, None, None].expand(b, sensors, leads, -1),
                rain_ahead[:, None].expand(b, sensors, -1, -1),
                self.lead[None, None].expand(b, sensors, -1, -1),
                self.sensor[None, :, None].expand(b, -1, leads, -1),
            ],
            -1,
        )
        return self.head(self.fuse(z)) + past_depth[:, -1, :, None, None]


def pinball(q, y, levels):
    """Mean quantile loss for forecast quantiles and observed depths."""
    error = y[..., None] - q
    return torch.maximum(levels * error, (levels - 1) * error).mean()


def fit_forecaster(
    model_factory,
    x_tr,
    x_va,
    levels,
    scaled_noise,
    *,
    seed=0,
    learning_rate=1e-3,
    batch_size=256,
    max_epochs=400,
    patience=40,
):
    # Training storms with fresh sensor noise in every batch; early stopping on the validation storms
    torch.manual_seed(seed)
    net = model_factory()
    opt = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=1e-4)
    best, wait, state, history = np.inf, 0, None, []
    for _ in range(max_epochs):
        net.train()
        losses = []
        for idx in torch.randperm(len(x_tr[0])).split(batch_size):
            pr, pd_, fr, y = (x[idx] for x in x_tr)
            opt.zero_grad()
            loss = pinball(
                net(pr, pd_ + scaled_noise * torch.randn_like(pd_), fr), y, levels
            )
            loss.backward()
            opt.step()
            losses.append(loss.item())
        net.eval()
        with torch.no_grad():
            v = pinball(net(*x_va[:3]), x_va[3], levels).item()
        history.append((np.mean(losses), v))
        if v < best - 1e-5:
            best, wait, state = v, 0, copy.deepcopy(net.state_dict())
        else:
            wait += 1
            if wait > patience:
                break
    if state is None:
        raise ValueError(
            "No finite validation loss. Check the depth scales and validation data."
        )
    net.load_state_dict(state)
    return net.eval(), np.array(history)


def group_storm_windows(lang, rain):
    """Match each event to its first source window and group overlapping windows."""
    windows = np.lib.stride_tricks.sliding_window_view(lang, rain.shape[1])
    starts = []
    for index, series in enumerate(rain):
        matches = np.flatnonzero(np.abs(windows - series).max(1) < 0.01)
        if not len(matches):
            raise ValueError(
                f"Rainfall row {index} cannot be matched to the observed record."
            )
        starts.append(matches[0])
    start = np.asarray(starts, dtype=int)
    storm = np.empty(len(rain), int)
    group, end = -1, -1
    for i in np.argsort(start, kind="stable"):
        if start[i] > end:
            group += 1
        storm[i], end = group, max(end, start[i] + rain.shape[1] - 1)
    return start, storm
