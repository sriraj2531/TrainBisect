import ast
from base64 import b64decode
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

from experiments.day10_pack_cuda_source import EXTRA_FILES, build_source_archive


def test_candidate_pack_is_reproducible_and_uses_only_allowed_inputs(tmp_path):
    root = tmp_path / "checkout"
    files = {
        *EXTRA_FILES,
        Path("trainbisect/replay.py"),
        Path("experiments/day10_cuda_replay.py"),
        Path("examples/bisection_demo.py"),
    }
    excluded = (".git/config", ".codex/settings.py", "data/local.py", "tests/unrelated.py")
    for relative in (*files, *excluded):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"fixture for {relative}", encoding="utf-8")

    archive = tmp_path / "first.zip"
    digest = build_source_archive(root, archive)
    assert digest == build_source_archive(root, tmp_path / "second.zip")
    assert digest == sha256(archive.read_bytes()).hexdigest()
    assert archive.with_suffix(".zip.sha256").read_text(encoding="ascii").split()[0] == digest
    with ZipFile(archive) as package:
        assert set(package.namelist()) == {path.as_posix() for path in files}
    with pytest.raises(FileExistsError, match="fresh output path"):
        build_source_archive(root, archive)


NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def test_final_cuda_notebook_contains_clean_executable_cells():
    notebook = json.loads((NOTEBOOKS / "final_gpu_benchmark.ipynb").read_bytes())
    assert notebook["nbformat"] == 4
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code
    for cell in code:
        assert cell["execution_count"] is None and cell["outputs"] == []
        compile("".join(cell["source"]), cell["id"], "exec")


def test_final_cuda_notebook_embeds_the_checksummed_offline_source():
    notebook = json.loads((NOTEBOOKS / "final_gpu_benchmark.ipynb").read_bytes())
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
    expected = next(node.value for node in ast.parse(cells["settings"]).body
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "SOURCE_SHA256")
    embedded, = ast.parse(cells["embedded-source"]).body
    offline = (NOTEBOOKS / "trainbisect_final_source.zip").read_bytes()
    assert sha256(offline).hexdigest() == ast.literal_eval(expected)
    assert b64decode(ast.literal_eval(embedded.value), validate=True) == offline
