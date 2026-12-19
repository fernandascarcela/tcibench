"""Minority class and number of records needed to balance a training fold."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..preparation.utils import to_python_scalar


def generation_target(
    train: pd.DataFrame,
    target_column: str,
) -> tuple[Any, int]:
    """Return the minority class and the records needed to match the majority class."""

    counts = train[target_column].value_counts(dropna=False)

    if len(counts) != 2:
        raise ValueError("Generation requires a binary target.")

    majority_class = counts.idxmax()
    minority_class = counts.idxmin()

    majority_count = int(counts[majority_class])
    minority_count = int(counts[minority_class])
    records_to_generate = majority_count - minority_count

    if records_to_generate <= 0:
        raise ValueError("The training set is already balanced.")

    return to_python_scalar(minority_class), records_to_generate
