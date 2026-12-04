"""Запуск ноутбука проектным Python с сохранением результатов каждой ячейки."""

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import tempfile

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ml-2026-matplotlib"))
os.environ.setdefault("IPYTHONDIR", str(Path(tempfile.gettempdir()) / "ml-2026-ipython"))
os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(Path(tempfile.gettempdir()) / "ml-2026-jupyter"))

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    path = args.notebook.resolve()
    notebook = nbformat.read(path, as_version=4)
    code = "\n\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    notebook.metadata["execution_run"] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "runner_python": sys.executable,
        "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "data_manifest_sha256": hashlib.sha256(
            (Path(__file__).resolve().parent / "data/sources.json").read_bytes()
        ).hexdigest(),
        "clean_kernel": True,
        "mps_fallback": os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],
    }
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    def save_progress(cell, cell_index, **kwargs):
        nbformat.write(notebook, path)
        if cell.cell_type == "code":
            print(f"Ячейка {cell_index + 1}/{len(notebook.cells)} выполнена", flush=True)
            for output in cell.get("outputs", []):
                if output.output_type == "stream" and output.name == "stdout":
                    print(output.text.strip(), flush=True)

    client = NotebookClient(
        notebook,
        kernel_name="python3",
        timeout=1800,
        resources={"metadata": {"path": str(Path(__file__).resolve().parents[1])}},
        on_cell_executed=save_progress,
    )
    try:
        client.execute()
        notebook.metadata["execution_run"]["status"] = "completed"
    except Exception:
        notebook.metadata["execution_run"]["status"] = "failed"
        raise
    finally:
        notebook.metadata["execution_run"]["finished_at"] = datetime.now(timezone.utc).isoformat()
        nbformat.write(notebook, path)
    print(f"Готово: {path.name}", flush=True)


if __name__ == "__main__":
    main()
