"""Dataset representation used throughout scarcela."""

from __future__ import annotations

import pandas as pd

from .metadata import DatasetMetadata
from .preprocessing import DatasetPreprocessor


class Dataset:
    """Represent a tabular dataset and its associated operations."""

    def __init__(
        self,
        data: pd.DataFrame,
        metadata: DatasetMetadata,
        **split_options,
    ) -> None:
        """`split_options` go to `DatasetPreprocessor` (e.g. `split_strategy="holdout"`, `test_size=0.2`)."""

        self.data = data
        self.metadata = metadata
        self.preprocessing = DatasetPreprocessor(metadata, **split_options)
