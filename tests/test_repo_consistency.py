"""Repository-level consistency checks (notebook, honesty markers, fixture shape)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_required_files_exist():
    required = [
        "README.md",
        "MODEL_CARD_TEMPLATE.md",
        "Dockerfile",
        "requirements.txt",
        "requirements-gpu.txt",
        "pyproject.toml",
        "LICENSE",
        ".github/workflows/ci.yml",
        "data/sample_reviews.csv",
        "notebooks/colab_finetune.ipynb",
        "src/persian_ft/normalize.py",
        "src/persian_ft/labels.py",
        "src/persian_ft/evaluate.py",
        "src/persian_ft/baseline.py",
        "src/persian_ft/train_parsbert.py",
        "src/persian_ft/train_qwen_lora.py",
        "results/baseline_metrics.json",
        "results/confusion_matrix_tfidf_logreg.csv",
    ]
    missing = [rel for rel in required if not (ROOT / rel).exists()]
    assert not missing, f"Missing files: {missing}"


def test_notebook_is_valid_nbformat4():
    nb_path = ROOT / "notebooks" / "colab_finetune.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 10
    assert isinstance(nb["metadata"], dict)
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
    assert code_cells and md_cells
    for cell in nb["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert isinstance(cell["source"], list)
        assert "".join(cell["source"]).strip()
        assert isinstance(cell["metadata"], dict)
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None
            assert cell["outputs"] == []

    all_source = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "nvidia-smi" in all_source
    assert "HooshvareLab/bert-fa-base-uncased" in all_source
    assert "Qwen/Qwen2.5-1.5B-Instruct" in all_source
    assert "--use-4bit" in all_source
    assert "[TBD after GPU run]" in all_source


def test_readme_separates_measured_and_gpu_placeholders():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Measured locally" in readme
    assert "NOT executed here" in readme
    assert "[TBD after GPU run]" in readme
    assert "0.6667" in readme and "0.6614" in readme


def test_model_card_template_has_placeholders():
    card = (ROOT / "MODEL_CARD_TEMPLATE.md").read_text(encoding="utf-8")
    assert "[TBD after GPU run]" in card
    assert card.count("[TBD after GPU run") >= 20


def test_ci_workflow_references_tests_and_baseline():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pytest" in ci
    assert "persian_ft.baseline" in ci
    assert "colab_finetune.ipynb" in ci


def test_sample_fixture_shape():
    with (ROOT / "data" / "sample_reviews.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 150
    counts = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    assert counts == {"positive": 50, "negative": 50, "neutral": 50}
    assert all(r["text"] and r["id"] for r in rows)


def test_committed_baseline_results_match_readme_numbers():
    payload = json.loads((ROOT / "results" / "baseline_metrics.json").read_text(encoding="utf-8"))
    assert payload["dataset"]["n_samples"] == 150
    assert payload["dataset"]["n_test"] == 30
    logreg = payload["models"]["tfidf_logreg"]["metrics"]
    svm = payload["models"]["tfidf_linearsvm"]["metrics"]
    assert round(logreg["accuracy"], 4) == 0.6667
    assert round(logreg["macro_f1"], 4) == 0.6614
    assert round(svm["accuracy"], 4) == 0.6667
    assert round(svm["macro_f1"], 4) == 0.6609
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "0.6733" in readme and "0.6723" in readme
    assert "0.6800" in readme and "0.6791" in readme
