"""Information-based sensor placement and flood-map reconstruction for UrbanFloodSense.

These functions preserve the numerical operations and random-number order in the
original Step4 sensor-placement experiment. Callers supply map arrays, spatial
coordinates and experiment settings explicitly. Splitting scenarios and defining
candidate locations remain decisions made by the calling notebook.
"""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.utils.extmath import randomized_svd


@dataclass(frozen=True)
class ReconstructionData:
    """Arrays used to reconstruct spatial depth maps from sparse observations.

    ``training_maps`` and ``test_maps`` have shape (scenario * time, cell).
    ``centered_training_maps`` is training_maps minus ``mean_map``. Rows in both
    map arrays must keep each scenario's ``n_time_steps`` consecutive snapshots
    together. ``modes`` and ``eigenvalues`` are the training-map KL decomposition.
    ``n_training_scenarios`` determines the scenario-level validation draw.
    """

    training_maps: np.ndarray
    test_maps: np.ndarray
    centered_training_maps: np.ndarray
    mean_map: np.ndarray
    modes: np.ndarray
    eigenvalues: np.ndarray
    n_training_scenarios: int
    n_time_steps: int


@dataclass(frozen=True)
class NeuralReconstructionConfig:
    """Training settings, with defaults matching the original Step4 experiment."""

    seed: int = 0
    sigma: float = 0.05
    n_modes: int = 60
    hidden_units: int = 128
    learning_rate: float = 2e-3
    validation_fraction: float = 0.125
    max_epochs: int = 300
    batch_size: int = 512
    patience: int = 15
    min_delta: float = 1e-6


def kl_decomposition(Zt, *, target_variance=0.95, seed=0, n_components=60, n_iter=5):
    """Return mean, KL modes, eigenvalues, retained count and cumulative variance."""
    mu = Zt.mean(0)
    _, s, Vt = randomized_svd(
        Zt - mu, n_components=n_components, n_iter=n_iter, random_state=seed
    )
    explained = np.cumsum(s**2) / ((Zt - mu) ** 2).sum()
    return (
        mu,
        Vt,
        s**2 / (len(Zt) - 1),
        int(np.searchsorted(explained, target_variance) + 1),
        explained,
    )


def greedy_design(
    Ht, Xi, lam_k, allowed, xs, ys, n_max, n_maps=0, *, sigma=0.05, min_spacing=100.0
):
    """Select sites sequentially by conditional Gaussian expected information gain.

    Ht contains training maps (snapshot, cell); Xi contains target KL coefficients
    (snapshot, mode); lam_k gives their prior variances. ``allowed``, ``xs`` and
    ``ys`` correspond to the columns of Ht. Returns selected column indices,
    cumulative information, diagnostic gain maps and posterior mode variances.
    """
    Ha = Ht - Ht.mean(0)
    m = len(Ht) - 1
    Scc = Ha.T @ Ha / m  # Cov(h_c, h_c') among sites
    Sxc = Xi.T @ Ha / m  # Cov(Z, h_c)
    A = np.diag(lam_k).astype(float)  # Cov(Z): KL coefficients are uncorrelated
    logdet0 = np.linalg.slogdet(A)[1]
    ok = allowed.copy()
    chosen, eig, maps, post_var = [], [], [], []
    for step in range(n_max):
        if not ok.any():
            raise ValueError(
                f"Only {step} admissible sites remain in the design at the requested spacing. "
                "Reduce the requested network size or revise the candidate mask."
            )
        q = np.einsum("ic,ij,jc->c", Sxc, np.linalg.inv(A), Sxc) / (
            np.diag(Scc) + sigma**2
        )
        gain = -0.5 * np.log(np.clip(1 - q, 1e-12, None))  # step 2: EIG of every site
        if step < n_maps:
            maps.append(gain.copy())
        gain[~ok] = -np.inf
        b = int(np.argmax(gain))  # step 3: the best admissible site
        chosen.append(b)
        sb = Scc[b, b] + sigma**2  # condition every moment on the noisy reading at b
        scb, sxb = Scc[:, b].copy(), Sxc[:, b].copy()
        Scc -= np.outer(scb, scb) / sb
        Sxc -= np.outer(sxb, scb) / sb
        A -= np.outer(sxb, sxb) / sb
        eig.append(0.5 * (logdet0 - np.linalg.slogdet(A)[1]))
        post_var.append(np.diag(A).copy())
        ok &= np.hypot(xs - xs[b], ys - ys[b]) >= min_spacing
        ok[b] = False
    return np.array(chosen), np.array(eig), np.array(maps), np.array(post_var)


def stop_rule(eig, *, min_gain=0.5 * np.log(2)):
    """Count additions before the first marginal gain below the threshold.

    If every evaluated addition meets the threshold, return the sequence length.
    """
    below = np.flatnonzero(np.diff(np.r_[0, eig]) < min_gain)
    return int(below[0]) if len(below) else len(eig)


def linear_reconstruction(S, rng, data, *, sigma=0.05):
    """Return nonnegative Gaussian posterior-mean maps from noisy test readings."""
    Zc, Zte, mu = data.centered_training_maps, data.test_maps, data.mean_map
    Ya = Zc[:, S]
    Cyy = Ya.T @ Ya / (len(Ya) - 1) + sigma**2 * np.eye(len(S))
    W = np.linalg.solve(Cyy, (Zc.T @ Ya / (len(Ya) - 1)).T).T
    y_obs = Zte[:, S] + rng.normal(0, sigma, (len(Zte), len(S)))
    return np.clip(mu + (y_obs - mu[S]) @ W.T, 0, None)


def neural_reconstruction(S, rng, data, *, config=None):
    """Train a sensor-to-KL network and return test maps, loss history and scores.

    Noise and validation masks consume ``rng`` in the original notebook order.
    The network's torch seed is reset for each call. Validation scenarios are
    sampled from the supplied training set; KL modes and scaling use that whole
    training set, preserving the original experiment.
    """
    config = NeuralReconstructionConfig() if config is None else config
    Ztr, Zte = data.training_maps, data.test_maps
    Zc, mu = data.centered_training_maps, data.mean_map
    Vt, lam = data.modes, data.eigenvalues
    NT, n_modes = data.n_time_steps, config.n_modes
    torch.manual_seed(config.seed)
    xi_all = Zc @ Vt[:n_modes].T
    sd_xi, w = xi_all.std(0), torch.tensor(lam[:n_modes] / lam[0], dtype=torch.float32)
    y_tr = Ztr[:, S] + rng.normal(0, config.sigma, (len(Ztr), len(S)))
    y_te = Zte[:, S] + rng.normal(0, config.sigma, (len(Zte), len(S)))
    ym, ys = y_tr.mean(0), y_tr.std(0) + 1e-6
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    val = np.repeat(
        rng.random(data.n_training_scenarios) < config.validation_fraction, NT
    )  # validation scenarios for early stopping
    Xt, Yt, Xv, Yv = (
        t((y_tr[~val] - ym) / ys),
        t(xi_all[~val] / sd_xi),
        t((y_tr[val] - ym) / ys),
        t(xi_all[val] / sd_xi),
    )
    net = torch.nn.Sequential(
        torch.nn.Linear(len(S), config.hidden_units),
        torch.nn.SiLU(),
        torch.nn.Linear(config.hidden_units, config.hidden_units),
        torch.nn.SiLU(),
        torch.nn.Linear(config.hidden_units, n_modes),
    )
    opt = torch.optim.Adam(net.parameters(), config.learning_rate)
    loss = lambda a, b: (
        (net(a) - b) ** 2 * w
    ).mean()  # error weighted by mode variance
    best, wait, state, history = np.inf, 0, None, []
    for _ in range(config.max_epochs):
        epoch = []
        for idx in torch.randperm(len(Xt)).split(config.batch_size):
            opt.zero_grad()
            batch = loss(Xt[idx], Yt[idx])
            batch.backward()
            opt.step()
            epoch.append(batch.item())
        with torch.no_grad():
            v = loss(Xv, Yv).item()
        history.append((np.mean(epoch), v))
        if v < best - config.min_delta:
            best, wait, state = (
                v,
                0,
                {n: p.clone() for n, p in net.state_dict().items()},
            )
        else:
            wait += 1
            if wait > config.patience:
                break
    if state is None:
        raise ValueError(
            "No finite validation loss. Check the coefficient scales and validation draw."
        )
    net.load_state_dict(state)
    with torch.no_grad():
        xi = net(t((y_te - ym) / ys)).numpy() * sd_xi
    return np.clip(mu + xi @ Vt[:n_modes], 0, None), np.array(history), xi


def peak_of(maps, *, n_time_steps=24):
    """Return the temporal maximum of each consecutive scenario block."""
    return maps.reshape(-1, n_time_steps, maps.shape[1]).max(1)


def rmse(a, b):
    """Return root mean squared error over all array entries."""
    return np.sqrt(((a - b) ** 2).mean())


def spaced_order(order, n_max, *, x, y, min_spacing=100.0):
    """Take the first admissible sites of an ordering under a spacing constraint."""
    picked = []
    for c in order:
        if all(np.hypot(x[c] - x[p], y[c] - y[p]) >= min_spacing for p in picked):
            picked.append(c)
            if len(picked) == n_max:
                break
    return np.array(picked)
