"""Check that the installed libraries still run the lessons. No API keys or LLM calls."""

import importlib
import re
import runpy
from pathlib import Path

import matplotlib as mpl
import pandas as pd
import pytest
from jupyter_client.manager import start_new_kernel

ROOT = Path(__file__).parent.parent
DOCS_DIR = ROOT / "docs"

# Shown only as an aside for readers who prefer another provider. It was never
# one of the project's dependencies.
NOT_INSTALLED = {"anthropic"}


def _blocks(md_path: Path) -> list[str]:
    return re.findall(r"```python\n(.*?)```", md_path.read_text(), re.DOTALL)


def _lesson_imports() -> list[str]:
    lines = {
        line
        for md_file in DOCS_DIR.glob("*.md")
        for block in _blocks(md_file)
        for line in block.splitlines()
        if re.match(r"(from \S+ )?import ", line)
    }
    return sorted(line for line in lines if line.split()[1] not in NOT_INSTALLED)


@pytest.mark.parametrize("line", _lesson_imports())
def test_lesson_import(line: str) -> None:
    words = line.replace(",", " ").split()
    module = importlib.import_module(words[1])
    if words[0] == "from":
        for name in words[3:]:
            assert hasattr(module, name) or importlib.import_module(
                f"{words[1]}.{name}"
            )


def test_download_script_imports() -> None:
    assert importlib.import_module("download").FILE_LIST


def test_traditional_model_lesson(tmp_path: Path) -> None:
    """Run the scikit-learn code from evaluate.md, exactly as written."""
    mpl.use("Agg")
    starts = (
        "training_input, test_input",
        "from sklearn.metrics import ConfusionMatrixDisplay",
        "from sklearn.svm",
        "vectorizer = ",
        "model = pipeline.fit",
        "predictions = model.predict",
        "print(classification_report(test_output, predictions))",
        "ConfusionMatrixDisplay.from_predictions(test_output, predictions)",
    )
    blocks = _blocks(DOCS_DIR / "evaluate.md")
    code = ["from sklearn.model_selection import train_test_split"]
    for start in starts:
        code.append(next(block for block in blocks if block.startswith(start)))
    script = tmp_path / "lesson.py"
    script.write_text("\n".join(code))

    sample_df = pd.read_csv(DOCS_DIR / "_static" / "sample.csv")
    result = runpy.run_path(str(script), init_globals={"sample_df": sample_df})

    accuracy = (result["predictions"] == result["test_output"]).mean()
    assert round(accuracy, 2) == 0.67  # The figure the lesson prints

    import matplotlib.pyplot as plt

    chart = tmp_path / "matrix.png"
    plt.savefig(chart)
    plt.close("all")
    assert chart.stat().st_size > 0


def test_notebook_kernel_runs_a_cell() -> None:
    """The lessons run in notebooks, which need a working Python kernel."""
    manager, client = start_new_kernel(kernel_name="python3")
    try:
        reply = client.execute_interactive(
            "assert 2 + 2 == 4", timeout=30, output_hook=lambda _: None
        )
        assert reply["content"]["status"] == "ok"
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
