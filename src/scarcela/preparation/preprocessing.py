"""Dataset cleaning and stratified train/test splits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from ..config import DEFAULT_EXPERIMENT_CONFIG
from .metadata import DatasetMetadata
from .utils import target_counts, to_python_scalar


DEFAULT_NUMERIC_DECIMALS = 4
SPLIT_STRATEGIES = ("kfold", "holdout")


class DatasetPreprocessor:
    """Clean datasets and create stratified train/test splits (k-fold or hold-out)."""

    def __init__(
        self,
        metadata: DatasetMetadata,
        *,
        split_strategy: str = DEFAULT_EXPERIMENT_CONFIG.split_strategy,
        split_seed: int = DEFAULT_EXPERIMENT_CONFIG.split_seed,
        n_splits: int = DEFAULT_EXPERIMENT_CONFIG.n_splits,
        test_size: float = DEFAULT_EXPERIMENT_CONFIG.test_size,
        numeric_decimals: int = DEFAULT_NUMERIC_DECIMALS,
    ) -> None:
        
        if split_strategy not in SPLIT_STRATEGIES:
            raise ValueError(f"split_strategy must be one of {SPLIT_STRATEGIES}, got {split_strategy!r}.")
        
        self.metadata = metadata
        self.split_strategy = split_strategy
        self.split_seed = split_seed
        self.n_splits = n_splits
        self.test_size = test_size
        self.numeric_decimals = numeric_decimals

    def clean(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Drop columns, rows with missing values, constant columns and duplicates; round numeric columns. Returns data and stats."""

        target = self.metadata.target_column
        if df[target].isna().all():
            raise ValueError(f"Target column '{target}' contains only missing values.")

        all_missing_columns = [c for c in df.columns if c != target and df[c].isna().all()]
        columns_to_drop = list(dict.fromkeys([*self.metadata.columns_to_drop, *all_missing_columns]))
        missing_by_column = df.isna().sum()
        working = df.drop(columns=columns_to_drop).copy()

        missing_mask = working.isna().any(axis=1)
        discarded_missing = working.loc[missing_mask]
        cleaned = working.loc[~missing_mask].copy()

        # novo: columns left with a single value after removing missing rows carry no information
        constant_columns = [c for c in cleaned.columns if c != target and cleaned[c].nunique(dropna=False) <= 1]
        cleaned = cleaned.drop(columns=constant_columns)

        numeric_columns = [c for c in self.metadata.numeric_columns if c in cleaned.columns]
        if numeric_columns:
            cleaned[numeric_columns] = cleaned[numeric_columns].round(self.numeric_decimals)

        duplicate_mask = cleaned.duplicated(keep="first")
        discarded_duplicates = cleaned.loc[duplicate_mask]
        cleaned = cleaned.loc[~duplicate_mask].reset_index(drop=True)

        missing_counts = target_counts(discarded_missing, target)
        duplicate_counts = target_counts(discarded_duplicates, target)
        stats = {
            "original_rows": len(df),
            "cleaned_rows": len(cleaned),
            "dropped_columns": columns_to_drop,
            "all_missing_columns": all_missing_columns,
            "constant_columns_after_cleaning": constant_columns,  # novo
            "missing_values_before_cleaning": int(missing_by_column.sum()),
            "missing_values_by_column_before_cleaning": {c: int(n) for c, n in missing_by_column.items() if n},
            "removed_missing_rows": len(discarded_missing),
            "removed_duplicate_rows": len(discarded_duplicates),
            "numeric_decimals": self.numeric_decimals,
            "target_counts_before_cleaning": target_counts(working, target),
            "target_counts_after_cleaning": target_counts(cleaned, target),
            "discarded_missing_by_target": missing_counts,
            "discarded_duplicate_by_target": duplicate_counts,
            "discarded_total_by_target": self._sum_counts(missing_counts, duplicate_counts),
        }
        return cleaned, stats

    def split(self, df: pd.DataFrame) -> list[tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]]:
        """Create stratified train/test pairs: one per fold (k-fold) or a single one (hold-out, fold 0)."""

        target = self.metadata.target_column
        settings = {"n_splits": self.n_splits} if self.split_strategy == "kfold" else {"test_size": self.test_size}

        folds = []
        for fold_id, (train_idx, test_idx) in enumerate(self._split_indices(df)):
            train = df.iloc[train_idx].copy().reset_index(drop=True)
            test = df.iloc[test_idx].copy().reset_index(drop=True)
            audit = {
                "fold": fold_id,
                "split_strategy": self.split_strategy,
                **settings,
                "split_seed": self.split_seed,
                "input_rows": len(df),
                "train_rows": len(train),
                "test_rows": len(test),
                "train_target_counts": target_counts(train, target),
                "test_target_counts": target_counts(test, target),
                **self._imbalance_summary(train),
            }
            folds.append((train, test, audit))
        return folds

    def _split_indices(self, df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Train/test row positions of each split, stratified by the target."""

        target = df[self.metadata.target_column]
        if self.split_strategy == "kfold":
            splitter = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.split_seed)
            return list(splitter.split(df, target))

        train_idx, test_idx = train_test_split(
            np.arange(len(df)), test_size=self.test_size, stratify=target, random_state=self.split_seed
        )
        return [(np.sort(train_idx), np.sort(test_idx))]

    def _imbalance_summary(self, train: pd.DataFrame) -> dict[str, Any]:
        """Majority and minority class of the training split and how many records balance them."""

        counts = train[self.metadata.target_column].value_counts()
        majority_class, minority_class = counts.idxmax(), counts.idxmin()
        majority_count, minority_count = int(counts[majority_class]), int(counts[minority_class])
        return {
            "majority_class": to_python_scalar(majority_class),
            "minority_class": to_python_scalar(minority_class),
            "majority_count": majority_count,
            "minority_count": minority_count,
            "imbalance_ratio": majority_count / minority_count,
            "samples_to_balance": majority_count - minority_count,
        }

    @staticmethod
    def _sum_counts(*count_maps: dict[str, int]) -> dict[str, int]:
        """Add up target-count dictionaries."""

        result: dict[str, int] = {}
        for count_map in count_maps:
            for value, count in count_map.items():
                result[value] = result.get(value, 0) + count
        return result
