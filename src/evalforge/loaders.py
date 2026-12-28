"""Local JSON and JSONL loaders for scenarios and traces."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import BinaryIO

from evalforge.schemas import (
    MAX_SCENARIO_BYTES,
    MAX_TRACE_BYTES,
    BenchmarkScenario,
    Trace,
)
from evalforge.validation import validate_trace_against_scenario


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON object contains a duplicate key")
        result[key] = value
    return result


def _read_json(path: Path, *, max_bytes: int) -> object:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise OSError(f"could not read {path}: {exc}") from exc
    if len(payload) > max_bytes:
        raise ValueError(f"{path} exceeds the {max_bytes}-byte file limit")
    try:
        return json.loads(payload, object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path} is not valid UTF-8 JSON: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{path} is invalid JSON: {exc}") from exc


def load_benchmark(path: str | Path) -> BenchmarkScenario:
    """Load and structurally validate one benchmark scenario JSON file."""
    file_path = Path(path)
    return BenchmarkScenario.model_validate(_read_json(file_path, max_bytes=MAX_SCENARIO_BYTES))


def load_trace(
    path: str | Path,
    *,
    scenario: BenchmarkScenario | None = None,
) -> Trace:
    """Load one trace; optionally validate its scenario ID and task snapshot."""
    file_path = Path(path)
    trace = Trace.model_validate(_read_json(file_path, max_bytes=MAX_TRACE_BYTES))
    if scenario is not None:
        validate_trace_against_scenario(trace, scenario)
    return trace


def _iter_bounded_jsonl_lines(stream: BinaryIO) -> Iterator[tuple[int, bytes | None]]:
    """Yield nonblank records by physical line number; None marks an oversized record.

    Read at most the byte limit plus one byte to detect an oversized record. If a
    consumer continues after None, discard the remainder in small chunks without
    accumulating it. Whitespace-only records remain ignored even beyond the limit.
    """
    line_number = 0
    while raw_line := stream.readline(MAX_TRACE_BYTES + 1):
        line_number += 1
        if len(raw_line) <= MAX_TRACE_BYTES:
            if not raw_line.isspace():
                yield line_number, raw_line
            continue

        # An oversized record may have a whitespace-only prefix. Establish that
        # it is nonblank before reporting an error, without retaining that prefix.
        while raw_line and raw_line.isspace() and not raw_line.endswith(b"\n"):
            raw_line = stream.readline(64 * 1024)
        if raw_line and not raw_line.isspace():
            yield line_number, None

        # The loader can raise immediately on None. The runner resumes here and
        # skips exactly one physical record before processing the next line.
        while raw_line and not raw_line.endswith(b"\n"):
            raw_line = stream.readline(64 * 1024)


def iter_traces_jsonl(
    path: str | Path,
    *,
    scenarios: Mapping[str, BenchmarkScenario] | None = None,
) -> Iterator[Trace]:
    """Yield validated traces from JSON Lines, reporting the source line on failure."""
    file_path = Path(path)
    try:
        with file_path.open("rb") as stream:
            for line_number, raw_line in _iter_bounded_jsonl_lines(stream):
                if raw_line is None:
                    raise ValueError(
                        f"{file_path}:{line_number} exceeds the {MAX_TRACE_BYTES}-byte trace limit"
                    )
                try:
                    payload = json.loads(raw_line, object_pairs_hook=_unique_object)
                    trace = Trace.model_validate(payload)
                    if scenarios is not None:
                        scenario = scenarios.get(trace.scenario_id)
                        if scenario is None:
                            raise ValueError(f"no scenario supplied for {trace.scenario_id!r}")
                        validate_trace_against_scenario(trace, scenario)
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(f"{file_path}:{line_number}: {exc}") from exc
                yield trace
    except OSError as exc:
        raise OSError(f"could not read {file_path}: {exc}") from exc
