# UrbanFloodSense

**Urban Flood Monitoring Network Design and Probabilistic Forecasting**

UrbanFloodSense uses an ensemble of simulated flood depths to place water-level sensors, forecast depth quantiles at those sites, and reconstruct inundation maps. The notebooks reproduce the analysis and figures for the Đống Đa, Hanoi case study. They read rainfall, depth grids, and map layers from external files in open formats. To generate new hydrodynamic runs, supply depth outputs from your own solver on the same grid.

## Package layout

| Location | Contents |
| --- | --- |
| `Notebook/` | Seven notebooks, numbered in run order, with their outputs cleared |
| `Src/urbanfloodsense/` | Input readers, rainfall analysis, sensor placement, forecasting, map reconstruction, and shared plotting |
| `Figure/` | Figures 1–10 from the source project, in 300 dpi PNG and PDF |
| `LICENSE` | MIT License for the code and documentation |

The package contains code and figure exports. Input datasets, generated arrays, tables, and model weights are supplied or created separately.

## Install and run

Use Python 3.11 or later. From the `Clean_code` directory, create a virtual environment and install the package.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ./Src
python -m ipykernel install --user --name urbanfloodsense --display-name UrbanFloodSense
```

In Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. To run all notebooks in order, point the command to the external input directory. Set a separate figure path to preserve the supplied reference exports.

```sh
urbanfloodsense --kernel urbanfloodsense \
  --data-root /path/to/inputs \
  --output-root ./Output \
  --figure-dir ./Output/Figures
```

Use `--steps 0 1 2 3` to run just the study map, validation, and ensemble analyses, or `--steps 4 5 6` to run the sensor and forecasting workflow. Each notebook runs in a fresh kernel. The command saves results in `Output/Results/` and executed notebooks in `Output/Executed_notebooks/`. Run steps 4, 5, and 6 in order with the same output directory.

For interactive use, set `UFLOODSENSE_DATA_ROOT`, start `jupyter lab`, and select the **UrbanFloodSense** kernel. Optionally set `UFLOODSENSE_OUTPUT_ROOT` and `UFLOODSENSE_FIGURE_DIR`. Their defaults are `Clean_code/Output` and `Clean_code/Figure`. Training uses the CPU. Set `UFLOODSENSE_THREADS` to change the PyTorch thread count. The hourly ensemble alone occupies about 8 GB as float32, and temporary arrays for selection and reconstruction require additional memory.

## External inputs

Use the paths below relative to `--data-root`. All rasters use a common regular grid in a projected CRS with metre units. Index rows from south to north and columns from west to east. Use metres for depth and elevation and millimetres for hourly rainfall.

| Path | Required contents | Notebook |
| --- | --- | --- |
| `grid.npz` | `x` and `y` as increasing one-dimensional cell-centre vectors, `crs` as a scalar string such as `EPSG:32648` | 00–06 |
| `terrain.npy` | Floating-point elevation array of shape `(ny, nx)`, including raised building cells | 00 |
| `maps/OSM_DongDa.gpkg` | `buildings` and `water` polygon layers and a `streets` line layer with a `highway` field | 00, 01, 03, 04, 06 |
| `maps/Vietnam_context.gpkg` | `countries` and `islands` layers for the locator map, with a `country` field in `countries` | 00 |
| `maps/sewer_network.gpkg` | `nodes` points with `id`, `type` and `ground`. Node type codes are 1 for manholes, 2 for storage basins, and 3 for outlets. `links` polylines with `id`, `type`, `size` and `length`. Link type codes are 1 for circular pipes and 3 for rectangular pipes. Use metres for numeric attributes. | 00 |
| `validation/max_depth.npy` | Event maximum depth, `(ny, nx)` | 01 |
| `validation/hourly_depth.npy` | Hourly event depth, `(25, ny, nx)` | 01 |
| `validation/rainfall.csv` | `time`, `rainfall_mm` for 25 consecutive hourly samples, aligned with validation depth | 01 |
| `validation/flood_marks.csv` | Nine rows with projected `x`, `y`, and surveyed depth `obs` in metres | 01 |
| `lang_hourly.csv` | Column `rainfall_mm`, with the complete May–October hourly series for 2008–2019 in year and hour order, 4,416 values per season | 02, 03, 05 |
| `ensemble/rainfall.csv` | Unique integer `run` and columns `h0` through `h24`. Keep original run IDs and full rainfall precision. | 02, 03, 05 |
| `ensemble/max_depth/run_<run>.npy` | Event maximum depth per run, shape `(ny, nx)`. Number runs consecutively from 1. Supply enough runs to select 1,020 stable cases for step 05. | 02–05 |
| `ensemble/hourly_depth/run_<run>.npy` | `(25, ny, nx)` depth per run, with the initial state at index 0. The loader drops that state and skips missing or shorter runs. | 04–06 |

NumPy arrays are read without pickled objects. Use `NaN` for dry or missing depth cells only where treating them as zero matches the study convention. Map layers must carry their CRS. Use the same map snapshot as the archived study to reproduce the street and permanent-water masks.

The event-frequency analysis uses the archived 25-sample rainfall windows. Forecasts align depth hours 1–24 with rainfall columns `h1`–`h24`. To draw a **new** historical rainfall ensemble, use `sample_historical_events`. This produces a CSV for separate hydrodynamic runs. To reproduce the manuscript analyses, use the archived rainfall and matching depth files.

```python
from pathlib import Path
from urbanfloodsense.io import load_hourly_rainfall
from urbanfloodsense.rainfall import sample_historical_events

rain = load_hourly_rainfall(Path('/path/to/inputs/lang_hourly.csv'))
events = sample_historical_events(rain, count=10_000, duration=25, minimum_mm=80, seed=0)
events.to_csv('/path/to/new_ensemble/rainfall.csv')
```

## Experiments and figures

| Notebook | What it does | Outputs |
| --- | --- | --- |
| `00_study_area.ipynb` | Maps the study area, sewer geometry, terrain, computational grid, and Lang rain gauge | Figure 1 |
| `01_event_validation.ipynb` | Compares flood marks with simulated maxima and shows hourly depth at each site | Figure 2 |
| `02_rainfall_frequency.ipynb` | Fits Gumbel IDF curves and compares event rainfall intensities with those curves | Figure 3 |
| `03_ensemble_inundation.ipynb` | Compares maximum depths across return-period classes and reports depth spread and inundated area | Figure 4 |
| `04_sensor_network_design.ipynb` | Fits Karhunen–Loève (KL) modes to street depths, selects sites by expected information gain under a spacing constraint, and compares linear and neural reconstruction | Figures 5–7 and `Step4_optimal_sensors.csv` |
| `05_probabilistic_forecasting.ipynb` | Trains and calibrates depth quantiles at sensor sites using three hours of history and rainfall at leads of 1–6 hours | Figures 8–9, scenario split, test forecasts, scores, and weights |
| `06_flood_map_reconstruction.ipynb` | Trains a neural mapping from sensor depths to KL coefficients and reconstructs test-event maximum depths from median sensor forecasts | Figure 10, map arrays and scores |

The rainfall and inundation analyses use the first 1,000 runs with maximum depth at or below 20 m. For sensor placement, 987 of those runs have complete hourly results. Notebook 04 reproduces the archived 790/197 random split and draws neural validation scenarios from the 790. Its street and candidate masks use the complete ensemble, and related rainfall windows can occur in both groups. This split preserves the experiment behind Figures 5–7.

Notebooks 05 and 06 use the first 1,000 stable runs with complete hourly results. Notebook 05 groups overlapping source rainfall windows before assigning 800 training, 100 validation, and 100 test scenarios. Its exact split rule depends on the storm sizes and rainfall classes in this archive. It uses simulated sensor observations with 0.05 m noise and known future rainfall. The resulting scores quantify performance under those inputs. Notebook 06 uses the same split and compares maximum depths over hours 6–24.

See the configuration cell of each notebook for the thresholds, model sizes, and seeds. Reuse the same input files, map snapshot, and seeds for comparison with the reference figures. Retrained scores and curves can vary with the numerical libraries, hardware, and CPU thread count. `Figure/` preserves the reference exports.

## License and attribution

The code and documentation are free to use, modify, and redistribute under the [MIT License](LICENSE), including for commercial use. Keep the copyright and license notices when redistributing the code. External input files and third-party map material retain their own terms. Map panels credit [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
