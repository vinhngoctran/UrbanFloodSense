"""Portable paths shared by all notebooks and command-line entry points."""

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    code_root: Path
    data_root: Path
    output_root: Path
    results_dir: Path
    figure_dir: Path


def get_paths(data_root=None, output_root=None, figure_dir=None):
    """Resolve external inputs and generated outputs without guessing a data path.

    UFLOODSENSE_DATA_ROOT must point to the directory containing the open-format inputs
    listed in README.md. Optional output variables keep reruns outside this code package.
    """
    code_root = Path(__file__).resolve().parents[2]
    data_root = data_root or os.environ.get("UFLOODSENSE_DATA_ROOT")
    if not data_root:
        raise ValueError(
            "Set UFLOODSENSE_DATA_ROOT to your external input directory. "
            "No datasets are distributed with UrbanFloodSense. See README.md."
        )
    data_root = Path(data_root).expanduser().resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"External data directory does not exist: {data_root}")
    output_root = (
        Path(
            output_root
            or os.environ.get("UFLOODSENSE_OUTPUT_ROOT", code_root / "Output")
        )
        .expanduser()
        .resolve()
    )
    figure_dir = (
        Path(
            figure_dir or os.environ.get("UFLOODSENSE_FIGURE_DIR", code_root / "Figure")
        )
        .expanduser()
        .resolve()
    )
    results_dir = output_root / "Results"
    for folder in (results_dir, figure_dir):
        folder.mkdir(parents=True, exist_ok=True)
    return ProjectPaths(code_root, data_root, output_root, results_dir, figure_dir)
