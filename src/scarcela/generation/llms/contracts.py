"""Data structures used to report synthetic data generation results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class GenerationSummary:
    """
    Counters of one LLM generation run (one fold of one model).

    Records:
    - requested_records: records needed to balance the fold (majority - minority).
    - returned_records: records returned by the successful calls.
    - invalid_records: returned records that break the schema (keys, types, enum, target).
    - valid_records: returned_records - invalid_records.

    A valid record is ignored, without being counted, if its context already has
    the records it needs. Otherwise the first matching filter discards it:
    - copied_prompt_records: identical to a reference example of the same call;
    - copied_train_records: identical to a training row;
    - duplicate_records: identical to a record already accepted in this fold.
    The others are accepted (accepted_records), so valid_records can exceed the
    sum of accepted and discarded records. copied_test_records counts accepted
    records identical to a test row; they are kept.

    Calls:
    - planned_calls: contexts in the sampling plan;
    - actual_calls: requests sent, including retries and failed requests;
    - retry_calls: requests after the first one of a context (same prompt and seed).

    Tokens are summed over successful calls; elapsed_seconds is the time of the
    whole fold. status is "completed" when accepted_records == requested_records,
    "failed" when no call succeeded and "incomplete" otherwise.
    """

    method: str
    model: str
    generation_seed: int
    minority_class: Any

    requested_records: int
    accepted_records: int

    returned_records: int
    valid_records: int

    planned_calls: int
    actual_calls: int
    retry_calls: int

    input_tokens: int
    output_tokens: int

    invalid_records: int
    duplicate_records: int
    copied_prompt_records: int
    copied_train_records: int
    copied_test_records: int

    elapsed_seconds: float
    status: Literal["completed", "incomplete", "failed"]


@dataclass(frozen=True)
class GenerationRunResult:
    """Artifacts produced by one synthetic data generation run."""

    summary: GenerationSummary
    synthetic_data_path: Path
    report_path: Path
