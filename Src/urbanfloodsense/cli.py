"""Run numbered study notebooks in fresh kernels and save executed copies."""

import argparse
import os

import nbformat
from nbclient import NotebookClient

from .config import get_paths


def main():
    parser = argparse.ArgumentParser(description="Run the UrbanFloodSense notebooks.")
    parser.add_argument(
        "--data-root",
        help="External input directory. Defaults to UFLOODSENSE_DATA_ROOT.",
    )
    parser.add_argument(
        "--output-root", help="Directory for generated results and executed notebooks."
    )
    parser.add_argument("--figure-dir", help="Directory for regenerated figures.")
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        choices=range(7),
        default=list(range(7)),
        help="Notebook numbers to run, in order. Defaults to 0 through 6.",
    )
    parser.add_argument("--kernel", default="python3", help="Jupyter kernel name.")
    args = parser.parse_args()
    try:
        paths = get_paths(args.data_root, args.output_root, args.figure_dir)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    os.environ.update(
        UFLOODSENSE_DATA_ROOT=str(paths.data_root),
        UFLOODSENSE_OUTPUT_ROOT=str(paths.output_root),
        UFLOODSENSE_FIGURE_DIR=str(paths.figure_dir),
    )
    os.environ.setdefault("MPLBACKEND", "Agg")
    executed = paths.output_root / "Executed_notebooks"
    executed.mkdir(exist_ok=True)
    for step in args.steps:
        (path,) = (paths.code_root / "Notebook").glob(f"{step:02d}_*.ipynb")
        print(f"Running {path.name}", flush=True)
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(
            notebook,
            kernel_name=args.kernel,
            timeout=None,
            resources={"metadata": {"path": str(paths.code_root)}},
        )
        result_path = executed / path.name
        try:
            client.execute()
        finally:
            nbformat.write(notebook, result_path)
        print(f"Saved {result_path}", flush=True)


if __name__ == "__main__":
    main()
