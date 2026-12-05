"""Learn full-domain depth maps from sensor depths via KL coefficients."""

import copy
import numpy as np
import torch
from torch import nn
from sklearn.utils.extmath import randomized_svd


def train_map_reconstruction(
    train_maps,
    train_depth,
    validation_maps,
    validation_depth,
    *,
    seed=0,
    target_variance=0.995,
    sensor_noise=0.05,
    width=256,
    learning_rate=2e-3,
    batch_size=512,
    max_epochs=400,
    patience=30,
):
    """Return a map predictor, loss history, retained KL mode count and spectrum.

    Arrays have shape (scenario, hour, cell) for maps and (scenario, hour,
    sensor) for depths. The caller supplies the spatial mask and storm split.
    """
    S = train_depth.shape[-1]
    # KL (PCA) modes of the training maps
    Ytr = train_maps.reshape(-1, train_maps.shape[-1]).astype(np.float32)
    mu = Ytr.mean(0)
    _, s, Vt = randomized_svd(
        Ytr - mu, n_components=min(200, *Ytr.shape), n_iter=4, random_state=seed
    )
    explained = np.cumsum(s**2) / ((Ytr - mu) ** 2).sum()
    K = int(np.searchsorted(explained, target_variance) + 1)
    if K > len(explained):
        raise ValueError(
            "The available KL modes do not explain the requested variance fraction."
        )
    V, lam = Vt[:K], s[:K] ** 2 / (len(Ytr) - 1)
    del Ytr

    def coef(maps):
        return (maps.reshape(-1, train_maps.shape[-1]) - mu) @ V.T

    XI_SD = coef(train_maps).std(0)
    IN_MU, IN_SD = train_depth.reshape(-1, S).mean(0), train_depth.reshape(-1, S).std(0)
    WEIGHT = torch.tensor(
        lam / lam[0], dtype=torch.float32
    )  # error weighted by mode variance

    def as_input(d):
        return torch.tensor(((d.reshape(-1, S) - IN_MU) / IN_SD), dtype=torch.float32)

    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(S, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, K),
    )
    opt = torch.optim.Adam(net.parameters(), learning_rate)
    noise_scaled = torch.tensor(sensor_noise / IN_SD, dtype=torch.float32)
    x_tr, y_tr = (
        as_input(train_depth),
        torch.tensor(coef(train_maps) / XI_SD, dtype=torch.float32),
    )
    noisy_val = validation_depth + sensor_noise * np.random.default_rng(
        seed + 1
    ).standard_normal(validation_depth.shape)
    x_va, y_va = (
        as_input(noisy_val),
        torch.tensor(coef(validation_maps) / XI_SD, dtype=torch.float32),
    )

    def loss(inputs, target):
        return ((net(inputs) - target) ** 2 * WEIGHT).mean()

    best, wait, state, history = np.inf, 0, None, []
    for _ in range(max_epochs):
        net.train()
        losses = []
        for idx in torch.randperm(len(x_tr)).split(batch_size):
            opt.zero_grad()
            batch = loss(
                x_tr[idx] + noise_scaled * torch.randn_like(x_tr[idx]), y_tr[idx]
            )
            batch.backward()
            opt.step()
            losses.append(batch.item())
        net.eval()
        with torch.no_grad():
            v = loss(x_va, y_va).item()
        history.append((np.mean(losses), v))
        if v < best - 1e-6:
            best, wait, state = v, 0, copy.deepcopy(net.state_dict())
        else:
            wait += 1
            if wait > patience:
                break
    if state is None:
        raise ValueError(
            "No finite reconstruction validation loss. Check sensor and coefficient scales."
        )
    net.load_state_dict(state)
    net.eval()
    history = np.array(history)

    def reconstruct(d):
        # Sensor depths (..., S) -> depth maps (..., cells), m
        with torch.no_grad():
            xi = net(as_input(d)).numpy() * XI_SD
        return np.clip(mu + xi @ V, 0, None).reshape(*d.shape[:-1], -1)

    return reconstruct, history, K, explained
