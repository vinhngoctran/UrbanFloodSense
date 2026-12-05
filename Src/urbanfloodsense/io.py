"""Load open-format rainfall and depth inputs for the Hanoi workflow."""

from concurrent.futures import ThreadPoolExecutor
from itertools import count
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import CRS


def read_grid(path):
    """Read projected cell centres (x, y in metres) and a CRS string from NPZ."""
    with np.load(path, allow_pickle=False) as grid:
        x, y = (np.asarray(grid[key], dtype=float) for key in ("x", "y"))
        crs = CRS.from_user_input(str(grid["crs"].item()))
    for axis in (x, y):
        if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all():
            raise ValueError("Grid axes must be finite vectors of cell centres.")
        delta = np.diff(axis)
        if delta[0] <= 0 or not np.allclose(delta, delta[0]):
            raise ValueError("Grid axes must increase at constant spacing.")
    if not crs.is_projected or any(
        a.unit_conversion_factor != 1 for a in crs.axis_info[:2]
    ):
        raise ValueError("Grid CRS must be projected in metres.")
    return {"x": x, "y": y, "crs": crs}


def grid_extent(x, y):
    """Raster edge coordinates (left, right, bottom, top)."""
    dx, dy = x[1] - x[0], y[1] - y[0]
    return [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]


def read_depth(path, grid, *, steps=None):
    """Read depth in metres, as (y,x) or (time,y,x), with NaN mapped to zero."""
    depth = np.load(path, allow_pickle=False)
    shape = (len(grid["y"]), len(grid["x"]))
    if steps is not None:
        shape = (steps, *shape)
    if depth.shape != shape or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError(
            f"{path}: expected a floating-point depth array with shape {shape}."
        )
    if np.isinf(depth).any():
        raise ValueError(f"{path}: infinite depth is invalid.")
    return np.nan_to_num(depth)


def load_max_depth(ensemble, n, max_depth=20.0, *, include_maps=True):
    """Select the first n runs with maximum depth at or below the cutoff."""
    if n < 1:
        raise ValueError("Request at least one stable run.")
    ensemble = Path(ensemble)
    grid = read_grid(ensemble.parent / "grid.npz")
    runs, maps, unstable = [], [], []
    for run in count(1):
        path = ensemble / "max_depth" / f"run_{run}.npy"
        if not path.is_file():
            raise FileNotFoundError(
                f"Only {len(runs)} stable runs before missing {path}"
            )
        depth = read_depth(path, grid)
        if depth.max() > max_depth:
            unstable.append(run)
            continue
        runs.append(run)
        if include_maps:
            maps.append(depth)
        if len(runs) == n:
            return runs, unstable, np.stack(maps) if include_maps else None, grid


def load_hourly_depth(ensemble, runs, n_steps=25, workers=8):
    """Read complete hourly runs, retaining order and dropping the initial state."""
    ensemble = Path(ensemble)
    grid = read_grid(ensemble.parent / "grid.npz")
    runs = list(runs)

    def read(run):
        path = ensemble / "hourly_depth" / f"run_{run}.npy"
        if not path.is_file():
            return None
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        if raw.ndim == 3 and raw.shape[0] < n_steps:
            return None
        return read_depth(path, grid, steps=n_steps)[1:].copy()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        samples = list(pool.map(read, runs))
    kept = [run for run, sample in zip(runs, samples) if sample is not None]
    if not kept:
        raise ValueError(
            f"No complete {n_steps}-step depth arrays in {ensemble / 'hourly_depth'}"
        )
    return kept, np.stack([sample for sample in samples if sample is not None])


def load_ensemble_rainfall(ensemble, runs, steps=25):
    """Read rainfall (mm) in requested run order and hourly sample order."""
    table = pd.read_csv(Path(ensemble) / "rainfall.csv").set_index(
        "run", verify_integrity=True
    )
    values = table.loc[list(runs), [f"h{i}" for i in range(steps)]].to_numpy(
        dtype=np.float32
    )
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Ensemble rainfall must be finite and nonnegative.")
    return values


def load_hourly_rainfall(path):
    """Read an ordered observed rainfall record from a rainfall_mm CSV column."""
    values = pd.read_csv(path)["rainfall_mm"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Observed rainfall must be finite and nonnegative.")
    return values
