"""Shared scientific figure style and manuscript figure numbering."""

from pathlib import Path
import matplotlib.pyplot as plt
from .geospatial import MAJOR_ROADS, MINOR_ROADS

DEPTH_COLORS = [
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#256abf",
    "#184f95",
    "#0d366b",
]
SIM, OBS = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#b5b4ad"
LAND, BUILDING, STREET = "#eceae5", "#d2d0c9", "#ffffff"


def set_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,  # embed TrueType: editable text in the PDFs
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 14,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 14,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 1.0,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "axes.labelcolor": INK2,
            "savefig.facecolor": "white",
        }
    )


def draw_basemap(ax, osm, water_color=None):
    """Streets and building footprints (and optionally water bodies) beneath the data layers (zorder < 2)."""
    ax.set_facecolor(LAND)
    osm["buildings"].plot(ax=ax, color=BUILDING, linewidth=0, zorder=1, rasterized=True)
    streets = osm["streets"]
    streets[streets.highway.isin(MINOR_ROADS)].plot(
        ax=ax, color=STREET, linewidth=0.9, zorder=1.5, rasterized=True
    )
    streets[streets.highway.isin(MAJOR_ROADS)].plot(
        ax=ax, color=STREET, linewidth=2.4, zorder=1.6, rasterized=True
    )
    if water_color is not None:
        osm["water"].plot(
            ax=ax, color=water_color, linewidth=0, zorder=2.5, rasterized=True
        )


MANUSCRIPT_FIGURES = {
    "study_area": 1,
    "validation": 2,
    "rainfall_IDF": 3,
    "return_periods": 4,
    "sensor_KLE": 5,
    "sensor_EIG": 6,
    "sensor_reconstruction": 7,
    "forecast_events": 8,
    "forecast_skill": 9,
    "forecast_map_error_3h": 10,
}


def save_figure(fig, key, fig_dir):
    """Save a manuscript figure as Figure_<number>_<key>.png (300 dpi) and .pdf, trimmed to its content."""
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    stem = f"Figure_{MANUSCRIPT_FIGURES[key]:02d}_{key}"
    for ext in ("png", "pdf"):
        fig.savefig(
            Path(fig_dir) / f"{stem}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.05,
        )
    return stem
