"""Preparation report of a dataset: raw file, cleaning, folds and fingerprints."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .metadata import DatasetMetadata
from .utils import dataframe_fingerprint, file_sha256, target_counts, to_python_scalar


Fold = tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]


class DatasetReporter:
    """Build and save the preparation report of one dataset as JSON."""

    def __init__(
        self,
        metadata: DatasetMetadata,
        *,
        output_root: str | Path = "artifacts/dataset_reports",
    ) -> None:
        self.metadata = metadata
        self.output_root = Path(output_root)

    def profile(self, df: pd.DataFrame) -> dict[str, Any]:
        """Rows, columns, duplicates, missing values and class counts of a dataset."""

        missing = df.isna().sum()
        return {
            "rows": len(df),
            "columns": len(df.columns),
            "duplicate_rows": int(df.duplicated().sum()),
            "total_missing": int(missing.sum()),
            "missing_by_column": {column: int(count) for column, count in missing.items() if count},
            "target_counts": target_counts(df, self.metadata.target_column),
        }

    def build(
        self,
        raw_path: str | Path,
        raw: pd.DataFrame,
        cleaned: pd.DataFrame,
        cleaning_stats: dict[str, Any],
        folds: list[Fold],
    ) -> dict[str, Any]:
        """Report content. `cleaned` and `folds` are the outputs of `DatasetPreprocessor`."""

        return {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata": asdict(self.metadata),
            "raw": {"file": Path(raw_path).name, "sha256": file_sha256(raw_path), **self.profile(raw)},
            "cleaning": cleaning_stats,
            "cleaned": {"fingerprint": dataframe_fingerprint(cleaned), **self.profile(cleaned)},
            "column_summary": self._column_summary(cleaned),
            "folds": [
                {**audit, "train_fingerprint": dataframe_fingerprint(train),
                 "test_fingerprint": dataframe_fingerprint(test)}
                for train, test, audit in folds
            ],
        }

    def save(
        self,
        raw_path: str | Path,
        raw: pd.DataFrame,
        cleaned: pd.DataFrame,
        cleaning_stats: dict[str, Any],
        folds: list[Fold],
    ) -> Path:
        """Save the report as `<output_root>/<dataset_id>_report.json`."""

        report = self.build(raw_path, raw, cleaned, cleaning_stats, folds)
        self.output_root.mkdir(parents=True, exist_ok=True)
        path = self.output_root / f"{self.metadata.dataset_id}_report.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def _column_summary(self, df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        """Dtype, type, missing and unique values of each column; allowed values of categorical ones."""

        summary = {}
        for column in df.columns:
            column_type = self.metadata.columns[column]["type"]
            details = {
                "dtype": str(df[column].dtype),
                "type": column_type,
                "missing": int(df[column].isna().sum()),
                "unique": int(df[column].nunique(dropna=True)),
            }
            if column_type == "categorical":
                details["allowed_values"] = [
                    to_python_scalar(value) for value in sorted(df[column].dropna().unique(), key=str)
                ]
            summary[column] = details
        return summary
