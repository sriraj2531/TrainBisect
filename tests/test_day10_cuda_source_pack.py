import ast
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


@pytest.mark.parametrize("day", [10, 11])
def test_cuda_handoff_notebook_contains_clean_executable_cells(day):
    path = Path(__file__).resolve().parents[1] / f"notebooks/day{day}_cuda_replay.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for cell in code:
        assert cell["execution_count"] is None and cell["outputs"] == []
        source = "".join(cell["source"])
        compile(source, f"{path.name}:{cell['id']}", "exec")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "diagnosis_program" for target in node.targets
            ):
                compile(ast.literal_eval(node.value), f"{path.name}:diagnosis_program", "exec")
