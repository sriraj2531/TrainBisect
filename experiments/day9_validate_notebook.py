"""Execute the real notebook cells with CPU smoke settings and a pinned source ZIP."""

import argparse
import ast
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
from zipfile import ZipFile

import nbformat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=Path("notebooks/day9_gpu_benchmark.ipynb"))
    parser.add_argument("--source-zip", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", default="mlp,cnn")
    args = parser.parse_args()
    notebook = nbformat.read(args.notebook, as_version=4)
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if not cells or any(cell.execution_count is not None or cell.outputs for cell in cells):
        raise ValueError("The checked-in notebook must have clean execution metadata")
    for index, cell in enumerate(cells, 1):
        ast.parse(cell.source, filename=f"day9-cell-{index}")
        if any(marker in cell.source for marker in ("C:/", "C:\\", "ghp_", "github_pat_", "-----BEGIN PRIVATE KEY-----")):
            raise ValueError(f"Unexpected path or credential marker in cell {index}")

    import torch
    if torch.cuda.is_available():
        raise RuntimeError("This validator expects a CPU-only Python environment")

    os.environ.pop("TRAINBISECT_DAY9_LOCAL_SMOKE", None)
    normal = {}
    exec(compile(cells[0].source, "day9-default-config", "exec"), normal)
    try:
        exec(compile(cells[1].source, "day9-official-mode", "exec"), normal)
    except RuntimeError as error:
        if "Official GPU benchmark requires CUDA" not in str(error):
            raise
    else:
        raise RuntimeError("The official CUDA mode proceeded on a CPU-only host")

    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.environ.update(TRAINBISECT_DAY9_LOCAL_SMOKE="1", TRAINBISECT_DAY9_SMOKE_WORK=str(work),
                      TRAINBISECT_DAY9_SMOKE_ZIP=str(args.source_zip.resolve()),
                      TRAINBISECT_DAY9_SMOKE_DATA=str(args.data.resolve()),
                      TRAINBISECT_DAY9_SMOKE_MODELS=args.models)
    scope = {"__name__": "__main__"}
    with (work / "cells.log").open("w", encoding="utf-8") as stream, redirect_stdout(stream):
        for index, cell in enumerate(cells, 1):
            exec(compile(cell.source, f"day9-notebook-cell-{index}", "exec"), scope)
            stream.flush()

    report = scope["integrity"]
    if not report["complete"] or report["expected_device"] != "cpu":
        raise RuntimeError(json.dumps(report, indent=2))
    with ZipFile(scope["archive_path"]) as package:
        if package.testzip():
            raise ValueError("CPU smoke ZIP contains a corrupt entry")
    result = {"code_cells_executed": len(cells), "nbformat_validated": True,
              "official_cuda_gate": "rejected_missing_cuda", "cpu_smoke": report}
    (work / "notebook_validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
