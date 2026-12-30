"""Outputs of the example notebooks: filled by cell source, never stored in git."""
import importlib.util
import io
import json
import tarfile
from pathlib import Path

spec = importlib.util.spec_from_file_location("docs_outputs", Path(__file__).parents[1] / "tools/docs_outputs.py")
docs_outputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(docs_outputs)


def code(text: str, outputs: list | None = None) -> dict:
    """A code cell."""
    return {"cell_type": "code", "source": text, "outputs": outputs or [], "execution_count": None, "metadata": {}}


def test_fill_by_source():
    """A moved cell keeps its output, an edited one gets none, a local one stays."""
    run = {"cells": [code("a", [1]), code("b", [2]), code("c", [3])], "metadata": {}}
    nb = {"cells": [code("b"), code("a2"), code(["c"], [9])], "metadata": {}}
    assert docs_outputs.fill(nb, run) == [1]
    assert [c["outputs"] for c in nb["cells"]] == [[2], [], [9]]
    docs_outputs.fill(nb, run, force=True)
    assert nb["cells"][2]["outputs"] == [3]


def test_restore(tmp_path, monkeypatch):
    """Only known files are written; a local page stays unless forced."""
    monkeypatch.setattr(docs_outputs, "ROOT", tmp_path)
    (tmp_path / "examples").mkdir()
    (tmp_path / "examples/n.ipynb").write_text(json.dumps({"cells": [code("a")], "metadata": {}}))
    (tmp_path / "examples/old_result.html").write_text("local")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, text in {"examples/n.ipynb": json.dumps({"cells": [code("a", [1])], "metadata": {}}), "examples/new_result.html": "new",
                           "examples/old_result.html": "new", "setup.py": "x", "examples/../../x_result.html": "x"}.items():
            info = tarfile.TarInfo(name)
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text.encode()))
    docs_outputs.restore(buffer.getvalue())
    assert docs_outputs.has_outputs(json.loads((tmp_path / "examples/n.ipynb").read_text()))
    assert (tmp_path / "examples/new_result.html").read_text() == "new" and (tmp_path / "examples/old_result.html").read_text() == "local"
    assert not (tmp_path / "setup.py").exists() and not (tmp_path.parent / "x_result.html").exists()
    docs_outputs.restore(buffer.getvalue(), force=True)
    assert (tmp_path / "examples/old_result.html").read_text() == "new"
