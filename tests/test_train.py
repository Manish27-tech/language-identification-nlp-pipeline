"""Training orchestration on a tiny deterministic dataset."""

from __future__ import annotations

import json

import pandas as pd

from src import train as train_module
from src.generator import build_dataset


def test_train_pipeline_writes_artifacts(tmp_path, monkeypatch):
    rows = pd.DataFrame(
        build_dataset(train_per_language=30, test_per_language=10, seed=21)
    )
    data = {
        "train": rows[rows["split"] == "train"].drop(columns=["split"]).reset_index(drop=True),
        "test": rows[rows["split"] == "test"].drop(columns=["split"]).reset_index(drop=True),
    }
    monkeypatch.setattr(train_module, "load_dataset", lambda: data)
    artifacts = tmp_path / "artifacts"
    reports = tmp_path / "reports"
    payload = train_module.train_pipeline(
        cv_folds=2,
        random_state=0,
        artifacts_dir=artifacts,
        reports_dir=reports,
    )
    assert (artifacts / "model.joblib").exists()
    for name in (
        "metrics.json",
        "cv_scores.json",
        "dataset_summary.json",
        "feature_manifest.json",
        "confusion_matrix.png",
        "class_metrics.png",
        "cv_comparison.png",
        "language_support.png",
    ):
        assert (reports / name).exists()
    metadata = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["best_model"] == payload["best_model"]
    assert metadata["dataset"]["train_rows"] == 180
    assert payload["examples"]
    assert all(isinstance(value, int) for value in payload["metrics"]["confusion_matrix"][0])
