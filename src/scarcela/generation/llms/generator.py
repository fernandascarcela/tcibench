"""Orchestration for LLM-based synthetic tabular data generation."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from time import perf_counter
from typing import Any

import pandas as pd

from ...preparation.metadata import DatasetMetadata
from ...preparation.utils import dataframe_fingerprint, to_python_scalar
from ..target import generation_target
from .client import LLMClient
from .contracts import GenerationRunResult, GenerationSummary
from .prompt_builder import build_generation_messages
from .sampling import get_context


DEFAULT_MAX_ATTEMPTS_PER_CONTEXT = 10

# <output_root>/<dataset>/llms/<model>/
#     fold_0.csv ... fold_4.csv
#     report.json   (one report with every fold of this model)
DEFAULT_OUTPUT_ROOT = Path("artifacts/generation")
REPORT_FILENAME = "report.json"

# Country of the electricity grid used by CodeCarbon to convert energy into CO2.
ENERGY_COUNTRY = "BRA"


def run_generation(
    train: pd.DataFrame,
    metadata: DatasetMetadata,
    schema: dict[str, Any],
    sampling_plan: dict[str, Any],
    client: LLMClient,
    *,
    test: pd.DataFrame,
    fold_id: int,
    generation_seed: int,
    max_attempts_per_context: int = DEFAULT_MAX_ATTEMPTS_PER_CONTEXT,
    max_concurrent_calls: int = 1,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    overwrite: bool = False,
    measure_energy: bool = False,
) -> GenerationRunResult:
    """
    Generate minority-class records until the training set of one fold is balanced.

    For this generator, the method is the LLM itself: the model name defines
    the output folder.

    `test` is used only to count accepted records identical to a test row
    (copied_test_records); it never decides which records are kept.

    `max_concurrent_calls` sends the first attempt of up to that many contexts
    at the same time. Responses are still processed in context order, and
    retries happen at the same point as in a sequential run, so the accepted
    records do not depend on the concurrency level.

    `measure_energy` measures, with CodeCarbon, the energy of the whole machine
    while the calls of the fold run. Run it on the machine that serves the LLM.
    """

    if max_attempts_per_context < 1:
        raise ValueError("max_attempts_per_context must be at least 1.")

    if max_concurrent_calls < 1:
        raise ValueError("max_concurrent_calls must be at least 1.")

    if fold_id < 0:
        raise ValueError("fold_id must be non-negative.")

    model = client.config.model

    # Resolve the output paths first, so an existing fold is detected
    # before any LLM call is made.
    model_directory = _run_directory(metadata, model=model, output_root=output_root)
    synthetic_data_path = model_directory / f"fold_{fold_id}.csv"
    report_path = model_directory / REPORT_FILENAME

    existing_report = _load_report(report_path)
    fold_key = str(fold_id)

    if (
        synthetic_data_path.exists() or fold_key in existing_report["folds"]
    ) and not overwrite:
        raise FileExistsError(
            f"Fold {fold_id} already exists in {model_directory}. "
            "Use overwrite=True to replace it, or another output_root "
            "for generation replicates."
        )

    minority_class, records_to_generate = generation_target(
        train, metadata.target_column
    )

    _validate_sampling_plan(
        sampling_plan,
        train,
        metadata,
        records_to_generate,
    )

    records_per_batch = sampling_plan["records_per_batch"]
    examples_per_class = sampling_plan["examples_per_class"]
    planned_calls = sampling_plan["calls_required"]

    _validate_schema(
        schema,
        metadata.target_column,
        minority_class,
        records_per_batch,
    )

    print(
        f"\nDataset: {metadata.dataset_id} | "
        f"Model: {model} | "
        f"Fold: {fold_id} | "
        f"Minority class: {minority_class} | "
        f"Target records: {records_to_generate} | "
        f"Planned contexts: {planned_calls}\n"
    )

    columns = list(train.columns)
    train_keys = _frame_keys(train, columns)
    test_keys = _frame_keys(test, columns)

    accepted_records: list[dict[str, Any]] = []
    accepted_keys: set[tuple[Any, ...]] = set()
    totals: Counter[str] = Counter()
    errors: list[dict[str, Any]] = []

    tracker = _energy_tracker(metadata.dataset_id, model, fold_id) if measure_energy else None
    started_at_utc = _utc_now()
    started_at = perf_counter()

    def prepare(call_index: int) -> tuple[set[tuple[Any, ...]], list[dict[str, Any]]]:
        context = get_context(
            train,
            sampling_plan,
            dataset_id=metadata.dataset_id,
            call_index=call_index,
        )

        messages = build_generation_messages(
            context,
            metadata,
            minority_class=minority_class,
            records_per_batch=records_per_batch,
            examples_per_class=examples_per_class,
        )

        return _frame_keys(context, columns), messages

    with tracker or nullcontext(), ThreadPoolExecutor(max_workers=max_concurrent_calls) as pool:
        prepared = [prepare(call_index) for call_index in range(planned_calls)]

        # First attempts run ahead in a window of `max_concurrent_calls` contexts.
        first_attempts: dict[int, Future] = {}

        def submit_first_attempts(start_index: int) -> None:
            for index in range(start_index, min(start_index + max_concurrent_calls, planned_calls)):
                if index not in first_attempts:
                    first_attempts[index] = pool.submit(
                        _call_llm, client, prepared[index][1], schema, generation_seed,
                    )

        for call_index in range(planned_calls):
            if len(accepted_records) >= records_to_generate:
                break

            submit_first_attempts(call_index)

            context_keys, messages = prepared[call_index]
            records_needed = min(records_per_batch, records_to_generate - len(accepted_records))
            accepted_in_context = 0

            for attempt in range(max_attempts_per_context):
                if accepted_in_context >= records_needed:
                    break

                totals["actual_calls"] += 1
                if attempt > 0:
                    totals["retry_calls"] += 1

                # Retries are decided here, in context order, exactly as in a
                # sequential run, and sent immediately.
                if attempt == 0:
                    response, exc = first_attempts.pop(call_index).result()
                else:
                    response, exc = _call_llm(client, messages, schema, generation_seed)

                label = f"Context {call_index + 1}/{planned_calls} | Attempt {attempt + 1}"

                if exc is not None:
                    errors.append({"call": call_index + 1, "attempt": attempt + 1, "error": str(exc)})
                    print(f"{label} | Error: {exc}\n")
                    continue

                accepted, counts = _screen_records(
                    response.records,
                    schema,
                    columns=columns,
                    needed=records_needed - accepted_in_context,
                    context_keys=context_keys,
                    train_keys=train_keys,
                    test_keys=test_keys,
                    accepted_keys=accepted_keys,
                )

                accepted_records.extend(accepted)
                accepted_keys.update(_record_key(record, columns) for record in accepted)
                accepted_in_context += len(accepted)

                totals.update(counts)
                totals["successful_calls"] += 1
                totals["input_tokens"] += response.input_tokens or 0
                totals["output_tokens"] += response.output_tokens or 0

                print(
                    f"{label} | "
                    f"Returned: {counts['returned_records']} | "
                    f"Valid: {counts['valid_records']} | "
                    f"Accepted: {len(accepted)} | "
                    f"Block: {accepted_in_context}/{records_needed} | "
                    f"Total: {len(accepted_records)}/{records_to_generate} | "
                    f"Tokens: {response.input_tokens or 0} in, {response.output_tokens or 0} out"
                )

                print(
                    f"Discarded -> "
                    f"Format/schema: {counts['invalid_records']} | "
                    f"Duplicate: {counts['duplicate_records']} | "
                    f"Copied prompt: {counts['copied_prompt_records']} | "
                    f"Copied train: {counts['copied_train_records']} | "
                    f"Kept test copies: {counts['copied_test_records']}\n"
                )

        for future in first_attempts.values():
            future.cancel()

    elapsed_seconds = perf_counter() - started_at
    finished_at_utc = _utc_now()

    synthetic = pd.DataFrame(accepted_records, columns=columns)

    if not synthetic.empty:
        synthetic = synthetic.astype(
            {column: train[column].dtype for column in columns}
        )

    if len(accepted_records) == records_to_generate:
        status = "completed"
    elif totals["successful_calls"] == 0:
        status = "failed"
    else:
        status = "incomplete"

    # For this generator, method = LLM model.
    summary = GenerationSummary(
        method=model,
        model=model,
        generation_seed=generation_seed,
        minority_class=minority_class,
        requested_records=records_to_generate,
        accepted_records=len(accepted_records),
        returned_records=totals["returned_records"],
        valid_records=totals["valid_records"],
        planned_calls=planned_calls,
        actual_calls=totals["actual_calls"],
        retry_calls=totals["retry_calls"],
        input_tokens=totals["input_tokens"],
        output_tokens=totals["output_tokens"],
        invalid_records=totals["invalid_records"],
        duplicate_records=totals["duplicate_records"],
        copied_prompt_records=totals["copied_prompt_records"],
        copied_train_records=totals["copied_train_records"],
        copied_test_records=totals["copied_test_records"],
        elapsed_seconds=elapsed_seconds,
        status=status,
    )

    # Created even for incomplete runs, so their report can still be written.
    model_directory.mkdir(parents=True, exist_ok=True)

    if status == "completed":
        synthetic.to_csv(synthetic_data_path, index=False)

    fold_report: dict[str, Any] = {
        "synthetic_data_file": (
            synthetic_data_path.name
            if status == "completed"
            else None
        ),
        "train_fingerprint": dataframe_fingerprint(train),
        "sampling_seed": sampling_plan["sampling_seed"],
        "examples_per_class": examples_per_class,
        "records_per_batch": records_per_batch,
        "max_attempts_per_context": max_attempts_per_context,
        "max_concurrent_calls": max_concurrent_calls,
        "llm_config": {key: value for key, value in asdict(client.config).items() if key != "api_key"},
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "summary": asdict(summary),
    }

    if tracker is not None:
        fold_report["energy"] = _energy_report(tracker)

    if errors:
        fold_report["errors"] = errors

    # Re-read just before writing, so the report reflects the file on disk.
    report = _load_report(report_path)
    report["dataset_id"] = metadata.dataset_id
    report["model"] = model
    report["folds"][fold_key] = fold_report
    report["folds"] = dict(sorted(report["folds"].items(), key=lambda item: int(item[0])))
    report["totals"] = _report_totals(report["folds"])

    _write_json_atomic(report_path, report)

    return GenerationRunResult(
        summary=summary,
        synthetic_data_path=synthetic_data_path,
        report_path=report_path,
    )


def _screen_records(
    records: list[Any],
    schema: dict[str, Any],
    *,
    columns: list[str],
    needed: int,
    context_keys: set[tuple[Any, ...]],
    train_keys: set[tuple[Any, ...]],
    test_keys: set[tuple[Any, ...]],
    accepted_keys: set[tuple[Any, ...]],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """
    Apply the record filters to one response, in order.

    Invalid records are discarded. Valid records beyond `needed` are ignored
    without being counted. The others are discarded as copies of the prompt,
    copies of a training row or duplicates, or else accepted; accepted copies
    of a test row are only counted.
    """

    counts: Counter[str] = Counter(returned_records=len(records))
    accepted: list[dict[str, Any]] = []
    new_keys: set[tuple[Any, ...]] = set()

    for record in records:
        if not _is_valid_record(record, schema):
            counts["invalid_records"] += 1
            continue

        counts["valid_records"] += 1

        if len(accepted) >= needed:
            continue

        normalized_record = _normalize_record(record, columns)
        record_key = _record_key(normalized_record, columns)

        if record_key in context_keys:
            counts["copied_prompt_records"] += 1
        elif record_key in train_keys:
            counts["copied_train_records"] += 1
        elif record_key in accepted_keys or record_key in new_keys:
            counts["duplicate_records"] += 1
        else:
            accepted.append(normalized_record)
            new_keys.add(record_key)
            counts["copied_test_records"] += record_key in test_keys

    return accepted, counts


def _energy_tracker(dataset_id: str, model: str, fold_id: int) -> Any:
    """CodeCarbon tracker of the whole machine, offline and without its own files."""

    from codecarbon import OfflineEmissionsTracker

    return OfflineEmissionsTracker(
        country_iso_code=ENERGY_COUNTRY,
        tracking_mode="machine",
        output_methods=[],
        log_level="error",
        project_name=f"{dataset_id}/{model}/fold_{fold_id}",
    )


def _energy_report(tracker: Any) -> dict[str, Any]:
    """Energy (kWh), emissions (kg CO2eq) and hardware measured by CodeCarbon."""

    data = tracker.final_emissions_data

    return {
        "energy_kwh": data.energy_consumed,
        "gpu_energy_kwh": data.gpu_energy,
        "cpu_energy_kwh": data.cpu_energy,
        "ram_energy_kwh": data.ram_energy,
        "emissions_kg_co2eq": data.emissions,
        "duration_seconds": data.duration,
        "gpu_model": data.gpu_model,
        "cpu_model": data.cpu_model,
        "ram_total_gb": data.ram_total_size,
        "country_iso_code": data.country_iso_code,
        "tracking_mode": data.tracking_mode,
        "codecarbon_version": data.codecarbon_version,
    }


def _utc_now() -> str:
    """Current time in UTC, ISO 8601 with seconds."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _call_llm(
    client: LLMClient,
    messages: list[dict[str, Any]],
    schema: dict[str, Any],
    seed: int,
) -> tuple[Any, Exception | None]:
    """One LLM call. Errors are returned instead of raised, so they are handled in order."""

    try:
        return client.generate(messages, schema, seed=seed), None
    except Exception as exc:  # noqa: BLE001 - every API error counts as a failed attempt
        return None, exc


def _validate_sampling_plan(
    sampling_plan: dict[str, Any],
    train: pd.DataFrame,
    metadata: DatasetMetadata,
    records_to_generate: int,
) -> None:
    """Check that the sampling plan belongs to the current training data."""

    expected = {
        "dataset_id": metadata.dataset_id,
        "train_fingerprint": dataframe_fingerprint(train),
        "target_column": metadata.target_column,
        "records_to_generate": records_to_generate,
    }

    for key, value in expected.items():
        if sampling_plan.get(key) != value:
            raise ValueError(
                f"Sampling plan does not match the current '{key}'."
            )


def _validate_schema(
    schema: dict[str, Any],
    target_column: str,
    minority_class: Any,
    records_per_batch: int,
) -> None:
    """Check that the schema matches the generation target."""

    try:
        records_schema = schema["properties"]["records"]
        target_schema = records_schema["items"]["properties"][target_column]

    except KeyError as exc:
        raise ValueError("Invalid generation schema.") from exc

    if target_schema.get("const") != minority_class:
        raise ValueError("Schema target does not match the minority class.")

    if (
        records_schema.get("minItems") != records_per_batch
        or records_schema.get("maxItems") != records_per_batch
    ):
        raise ValueError(
            "Schema batch size does not match the sampling plan."
        )


def _is_valid_record(
    record: Any,
    schema: dict[str, Any],
) -> bool:
    """Validate one generated record against the flat record schema."""

    if not isinstance(record, dict):
        return False

    record_schema = schema["properties"]["records"]["items"]
    properties = record_schema["properties"]

    if set(record) != set(properties):
        return False

    for column, rules in properties.items():
        value = record[column]

        if not _matches_json_type(value, rules["type"]):
            return False

        if "const" in rules and value != rules["const"]:
            return False

        if "enum" in rules and value not in rules["enum"]:
            return False

    return True


def _matches_json_type(
    value: Any,
    json_type: str,
) -> bool:
    """Check whether a Python value matches a JSON primitive type; NaN and infinity are not numbers."""

    if json_type == "boolean":
        return isinstance(value, bool)

    if json_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)

    if json_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    if json_type == "string":
        return isinstance(value, str)

    return False


def _normalize_record(
    record: dict[str, Any],
    columns: list[str],
) -> dict[str, Any]:
    """Return a record in the training-column order."""

    return {
        column: to_python_scalar(record[column])
        for column in columns
    }


def _record_key(
    record: dict[str, Any],
    columns: list[str],
) -> tuple[Any, ...]:
    """Create a hashable representation of one record."""

    return tuple(
        to_python_scalar(record[column])
        for column in columns
    )


def _frame_keys(
    frame: pd.DataFrame,
    columns: list[str],
) -> set[tuple[Any, ...]]:
    """Create record keys for all rows in a DataFrame."""

    return {
        tuple(to_python_scalar(value) for value in row)
        for row in frame[columns].itertuples(index=False, name=None)
    }


def _load_report(report_path: Path) -> dict[str, Any]:
    """Load the model report, or return an empty one."""

    if not report_path.is_file():
        return {"folds": {}}

    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.setdefault("folds", {})
    return report


def _report_totals(folds: dict[str, Any]) -> dict[str, Any]:
    """Aggregate cost and outcome indicators over all folds of a model."""

    summaries = [fold["summary"] for fold in folds.values()]

    summed_fields = (
        "requested_records",
        "accepted_records",
        "returned_records",
        "valid_records",
        "invalid_records",
        "duplicate_records",
        "copied_prompt_records",
        "copied_train_records",
        "copied_test_records",
        "planned_calls",
        "actual_calls",
        "retry_calls",
        "input_tokens",
        "output_tokens",
        "elapsed_seconds",
    )

    totals: dict[str, Any] = {
        field: sum(summary.get(field, 0) for summary in summaries)
        for field in summed_fields
    }

    energies = [fold["energy"] for fold in folds.values() if "energy" in fold]
    if energies:
        totals["energy_kwh"] = sum(energy["energy_kwh"] for energy in energies)
        totals["emissions_kg_co2eq"] = sum(energy["emissions_kg_co2eq"] for energy in energies)
        totals["folds_with_energy"] = len(energies)

    totals["folds_completed"] = sorted(
        int(fold_id)
        for fold_id, fold in folds.items()
        if fold["summary"]["status"] == "completed"
    )
    totals["folds_not_completed"] = sorted(
        int(fold_id)
        for fold_id, fold in folds.items()
        if fold["summary"]["status"] != "completed"
    )

    return totals


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON through a temporary file, so a crash never truncates the report."""

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _run_directory(
    metadata: DatasetMetadata,
    *,
    model: str,
    output_root: str | Path,
) -> Path:
    """Return <output_root>/<dataset>/llms/<model>; the fold is the file name."""

    return (
        Path(output_root)
        / metadata.dataset_id
        / "llms"
        / _safe_name(model)
    )


def _safe_name(value: str) -> str:
    """Convert an identifier into a filesystem-safe name."""

    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
