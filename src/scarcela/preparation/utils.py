"""Shared preparation utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd


def target_counts(
    df: pd.DataFrame,
    target_column: str,
) -> dict[str, int]:
    """Count observations of each target class."""

    counts = df[target_column].value_counts(
        dropna=False
    )

    return {
        str(value): int(count)
        for value, count in counts.items()
    }


def to_python_scalar(
    value: Any,
) -> Any:
    """Convert NumPy/Pandas scalar values to native Python values."""

    return (
        value.item()
        if hasattr(value, "item")
        else value
    )


def file_sha256(
    path: str | Path,
) -> str:
    """SHA-256 of the bytes of a file."""

    hasher = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


TEXT_DTYPES = {"object", "string", "str"}


def dataframe_fingerprint(
    df: pd.DataFrame,
) -> str:
    """Create a stable fingerprint for a DataFrame.

    Text dtypes are hashed as "str", so pandas 2 (object) and pandas 3 (str) agree.
    """

    hasher = hashlib.sha256()

    hasher.update(
        "|".join(
            str(column)
            for column in df.columns
        ).encode("utf-8")
    )

    hasher.update(
        "|".join(
            "str" if str(dtype) in TEXT_DTYPES else str(dtype)
            for dtype in df.dtypes
        ).encode("utf-8")
    )

    hashed_rows = pd.util.hash_pandas_object(
        df,
        index=False,
    ).values

    hasher.update(
        hashed_rows.tobytes()
    )

    return hasher.hexdigest()