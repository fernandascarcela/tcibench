"""Default settings for reproducible dataset preparation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    split_strategy: str = "kfold"    # "kfold" (n_splits folds) or "holdout" (one split of test_size)
    split_seed: int = 42
    n_splits: int = 5
    test_size: float = 0.2


DEFAULT_EXPERIMENT_CONFIG = ExperimentConfig()
