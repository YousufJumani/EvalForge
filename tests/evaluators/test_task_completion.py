import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evalforge import (
    BenchmarkScenario,
    Trace,
    UnknownScenarioInteractionError,
)
from evalforge.evaluators.task_completion import evaluate_task_completion
from evalforge.loaders import load_benchmark

ROOT = Path(__file__).resolve().parents[2]
SCENARIO_PATH = ROOT / "benchmarks" / "task_completion" / "weather-chennai-convert-001.json"
TRACE_PATH = ROOT / "tests" / "fixtures" / "weather_trace.json"


def base_scenario() -> BenchmarkScenario:
    return load_benchmark(SCENARIO_PATH)


def base_trace_data() -> dict:
    return json.loads(TRACE_PATH.read_text(encoding="utf-8"))


def finding_codes(result) -> list[str]:
    return [finding.code for finding in result.findings]


def test_weather_fixture_completes_all_outcome_checks() -> None:
    trace = Trace.model_validate(base_trace_data())
    result = evaluate_task_completion(trace, base_scenario())

    assert result.status == "completed"
    assert result.required_field_coverage.model_dump() == {
        "numerator": 4,
        "denominator": 4,
        "score": 1.0,
    }
    assert result.required_phrase_coverage.model_dump() == {
        "numerator": 2,
        "denominator": 2,
        "score": 1.0,
    }
    assert result.outcome_check_accuracy.model_dump() == {
        "numerator": 3,
        "denominator": 3,
        "score": 1.0,
    }
    assert result.findings == []
    assert result.not_evaluated_reasons == []


def test_missing_final_response_in_complete_and_partial_traces() -> None:
    complete_data = base_trace_data()
    complete_data["final_response"] = None
    complete_result = evaluate_task_completion(
        Trace.model_validate(complete_data),
        base_scenario(),
    )
    assert complete_result.status == "completed"
    assert complete_result.required_field_coverage.score == 0.0
    assert complete_result.required_phrase_coverage.score == 0.0
    assert complete_result.outcome_check_accuracy.score == 0.0
    assert finding_codes(complete_result) == ["missing_final_response"]

    partial_data = base_trace_data()
    partial_data["capture_status"] = "partial"
    partial_data["final_response"] = None
    partial_result = evaluate_task_completion(
        Trace.model_validate(partial_data),
        base_scenario(),
    )
    assert partial_result.status == "not_evaluated"
    assert partial_result.required_field_coverage.score is None
    assert partial_result.required_phrase_coverage.score is None
    assert partial_result.outcome_check_accuracy.score is None
    assert partial_result.findings == []


def test_exact_checks_resolve_pointers_and_distinguish_missing_from_null() -> None:
    scenario = base_scenario().model_dump(mode="json")
    scenario["expected_outcome"]["response"] = {
        "exact_checks": [
            {"path": "/a~1b/1", "expected": None},
            {"path": "/a~1b/0/~0key", "expected": None},
            {"path": "/status", "expected": "complete"},
            {"path": "/summary", "expected": {"counts": [2, 3], "done": True}},
        ]
    }
    data = base_trace_data()
    data["final_response"] = {
        "data": {
            "a/b": [{"~key": None}],
            "status": "pending",
            "summary": {"done": True, "counts": [2, 3]},
        }
    }
    trace = Trace.model_validate(data)
    result = evaluate_task_completion(trace, BenchmarkScenario.model_validate(scenario))
    assert result.outcome_check_accuracy.model_dump() == {
        "numerator": 2,
        "denominator": 4,
        "score": 0.5,
    }
    assert [(finding.code, finding.path) for finding in result.findings] == [
        ("exact_value_mismatch", "/status"),
        ("missing_exact_value", "/a~1b/1"),
    ]
    scenario["expected_outcome"]["response"]["exact_checks"].reverse()
    assert evaluate_task_completion(trace, BenchmarkScenario.model_validate(scenario)) == result


@pytest.mark.parametrize(
    ("actual", "expected"),
    [(True, 1), (0, False), ("2", 2), ({"values": [1]}, {"values": [True]})],
)
def test_exact_checks_preserve_json_types_alongside_existing_checks(actual, expected) -> None:
    scenario = base_scenario().model_dump(mode="json")
    scenario["expected_outcome"]["response"]["exact_checks"] = [
        {"path": "/value", "expected": expected}
    ]
    data = base_trace_data()
    data["final_response"]["data"]["value"] = actual
    result = evaluate_task_completion(
        Trace.model_validate(data), BenchmarkScenario.model_validate(scenario)
    )
    assert result.outcome_check_accuracy.score == 3 / 4
    assert finding_codes(result) == ["exact_value_mismatch"]


@pytest.mark.parametrize(
    ("actual", "expected", "matches"),
    [
        (1, 1.0, True),
        (1.0, 1, True),
        (1, 1.5, False),
        (2**53 + 1, float(2**53), False),
    ],
)
def test_exact_checks_compare_integer_and_float_values(actual, expected, matches) -> None:
    spec = base_scenario().model_dump(mode="json")
    spec["expected_outcome"]["response"] = {
        "exact_checks": [{"path": "/count", "expected": expected}]
    }
    data = base_trace_data()
    data["final_response"] = {"data": {"count": actual}}
    result = evaluate_task_completion(
        Trace.model_validate(data), BenchmarkScenario.model_validate(spec)
    )
    assert result.outcome_check_accuracy.model_dump() == {
        "numerator": int(matches),
        "denominator": 1,
        "score": float(matches),
    }
    assert [(finding.code, finding.path) for finding in result.findings] == (
        [] if matches else [("exact_value_mismatch", "/count")]
    )


def test_exact_checks_compare_large_integers_without_float_conversion() -> None:
    spec = base_scenario().model_dump(mode="json")
    spec["expected_outcome"]["response"] = {
        "exact_checks": [{"path": "/count", "expected": 10**309}]
    }
    scenario = BenchmarkScenario.model_validate(spec)
    data = base_trace_data()
    for count, score in [(10**309, 1.0), (10**309 + 1, 0.0)]:
        data["final_response"] = {"data": {"count": count}}
        result = evaluate_task_completion(Trace.model_validate(data), scenario)
        assert result.outcome_check_accuracy.score == score


def test_exact_checks_with_missing_response_or_data() -> None:
    spec = base_scenario().model_dump(mode="json")
    spec["expected_outcome"]["response"] = {"exact_checks": [{"path": "/status", "expected": None}]}
    scenario = BenchmarkScenario.model_validate(spec)
    data = base_trace_data()
    data["final_response"] = {"text": "Done"}
    text_only = evaluate_task_completion(Trace.model_validate(data), scenario)
    assert finding_codes(text_only) == ["missing_exact_value"]

    data["final_response"] = None
    complete = evaluate_task_completion(Trace.model_validate(data), scenario)
    assert complete.outcome_check_accuracy.denominator == 1
    assert complete.outcome_check_accuracy.score == 0.0
    assert finding_codes(complete) == ["missing_final_response"]

    data["capture_status"] = "partial"
    partial = evaluate_task_completion(Trace.model_validate(data), scenario)
    assert partial.status == "not_evaluated"
    assert partial.outcome_check_accuracy.score is None
    assert partial.findings == []


def test_exact_checks_reject_invalid_pointer_escapes() -> None:
    spec = base_scenario().model_dump(mode="json")
    spec["expected_outcome"]["response"] = {"exact_checks": [{"path": "/bad~2", "expected": 1}]}
    with pytest.raises(ValidationError, match="invalid '~' escape"):
        BenchmarkScenario.model_validate(spec)


def test_numeric_tolerance_boundaries_and_invalid_numeric_values() -> None:
    scenario = base_scenario()
    # Expected 89.6 +/- 0.1 => [89.5, 89.7] inclusive
    for ok_value in (89.5, 89.7):
        data = base_trace_data()
        data["final_response"]["data"]["temperature_f"] = ok_value
        result = evaluate_task_completion(Trace.model_validate(data), scenario)
        assert result.outcome_check_accuracy.score == 1.0
        assert result.findings == []

    for bad_value in (89.49, 89.71, True, "89.6"):
        data = base_trace_data()
        trace = Trace.model_validate(data)
        assert trace.final_response is not None and trace.final_response.data is not None
        trace.final_response.data["temperature_f"] = bad_value
        result = evaluate_task_completion(trace, scenario)
        assert result.outcome_check_accuracy.model_dump() == {
            "numerator": 2,
            "denominator": 3,
            "score": 2 / 3,
        }
        assert finding_codes(result) == ["numeric_check_failed"]


@pytest.mark.parametrize("observed", [10**309, -(10**309)], ids=["positive", "negative"])
def test_numeric_checks_handle_huge_observed_integers(observed: int) -> None:
    data = base_trace_data()
    data["final_response"]["data"]["temperature_f"] = observed
    result = evaluate_task_completion(Trace.model_validate(data), base_scenario())

    assert result.outcome_check_accuracy.model_dump() == {
        "numerator": 2,
        "denominator": 3,
        "score": 2 / 3,
    }
    assert [(finding.code, finding.path) for finding in result.findings] == [
        ("numeric_check_failed", "/temperature_f")
    ]


@pytest.mark.parametrize("observed", [float("nan"), float("inf"), float("-inf")])
def test_numeric_checks_reject_non_finite_trace_values(observed: float) -> None:
    data = base_trace_data()
    trace = Trace.model_validate(data)
    data["final_response"]["data"]["temperature_f"] = observed
    with pytest.raises(ValidationError, match="finite JSON values"):
        Trace.model_validate(data)

    # A previously validated Trace may have been mutated since construction.
    assert trace.final_response is not None and trace.final_response.data is not None
    trace.final_response.data["temperature_f"] = observed
    with pytest.raises(ValidationError, match="finite JSON values"):
        evaluate_task_completion(trace, base_scenario())


def test_required_field_phrase_and_fact_mismatches() -> None:
    data = base_trace_data()
    data["final_response"]["text"] = "It is sunny in Chennai."
    data["final_response"]["data"]["condition"] = "cloudy"
    data["final_response"]["data"]["temperature_f"] = None
    trace = Trace.model_validate(data)

    result = evaluate_task_completion(trace, base_scenario())

    assert result.status == "completed"
    assert result.required_field_coverage.model_dump() == {
        "numerator": 3,
        "denominator": 4,
        "score": 0.75,
    }
    assert result.required_phrase_coverage.model_dump() == {
        "numerator": 1,
        "denominator": 2,
        "score": 0.5,
    }
    assert result.outcome_check_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 3,
        "score": 1 / 3,
    }
    assert finding_codes(result) == [
        "missing_required_field",
        "missing_required_phrase",
        "numeric_check_failed",
        "required_fact_mismatch",
    ]


def test_missing_and_ambiguous_fact_sources() -> None:
    missing_call_data = base_trace_data()
    missing_call_data["events"] = []
    missing_result = evaluate_task_completion(
        Trace.model_validate(missing_call_data),
        base_scenario(),
    )
    assert missing_result.status == "completed"
    assert missing_result.outcome_check_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 3,
        "score": 1 / 3,
    }
    assert finding_codes(missing_result) == ["missing_fact_source", "missing_fact_source"]

    partial_missing_data = base_trace_data()
    partial_missing_data["capture_status"] = "partial"
    partial_missing_data["events"] = []
    partial_result = evaluate_task_completion(
        Trace.model_validate(partial_missing_data),
        base_scenario(),
    )
    assert partial_result.status == "partially_evaluated"
    assert partial_result.outcome_check_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }

    untagged_data = base_trace_data()
    untagged_data["events"][0]["data"].pop("scenario_interaction_id")
    untagged_result = evaluate_task_completion(
        Trace.model_validate(untagged_data),
        base_scenario(),
    )
    assert untagged_result.status == "partially_evaluated"
    assert untagged_result.outcome_check_accuracy.model_dump() == {
        "numerator": 1,
        "denominator": 1,
        "score": 1.0,
    }
    assert finding_codes(untagged_result) == ["missing_fact_source", "missing_fact_source"]


def test_zero_checks_and_validation_contracts() -> None:
    empty_scenario = base_scenario()
    empty_scenario.expected_outcome.response.required_fields = []
    empty_scenario.expected_outcome.response.required_phrases = []
    empty_scenario.expected_outcome.response.numeric_checks = []
    empty_scenario.expected_outcome.response.required_facts = []

    zero_result = evaluate_task_completion(Trace.model_validate(base_trace_data()), empty_scenario)
    assert zero_result.status == "not_evaluated"
    assert zero_result.required_field_coverage.score is None
    assert zero_result.required_phrase_coverage.score is None
    assert zero_result.outcome_check_accuracy.score is None

    with pytest.raises(TypeError, match="Trace"):
        evaluate_task_completion({}, base_scenario())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BenchmarkScenario"):
        evaluate_task_completion(Trace.model_validate(base_trace_data()), {})  # type: ignore[arg-type]

    unknown = Trace.model_validate(base_trace_data())
    unknown.events[0].data.scenario_interaction_id = "unknown"  # type: ignore[union-attr]
    with pytest.raises(UnknownScenarioInteractionError):
        evaluate_task_completion(unknown, base_scenario())

    mutated = Trace.model_validate(base_trace_data())
    mutated.events[1].sequence = 1
    with pytest.raises(ValidationError):
        evaluate_task_completion(mutated, base_scenario())

    mismatch_scenario = base_scenario()
    mismatch_scenario.available_tools.append(copy.deepcopy(mismatch_scenario.available_tools[0]))
    mismatch_scenario.available_tools[1].name = "weather.forecast"
    mismatch_trace = Trace.model_validate(base_trace_data())
    mismatch_trace.events[0].data.tool_name = "weather.forecast"  # type: ignore[union-attr]
    mismatch_result = evaluate_task_completion(mismatch_trace, mismatch_scenario)
    assert mismatch_result.status == "not_evaluated"


def test_deterministic_sorting_and_json_round_trip() -> None:
    data = base_trace_data()
    data["final_response"]["text"] = "No temperature."
    data["final_response"]["data"]["condition"] = "rainy"
    trace = Trace.model_validate(data)

    first = evaluate_task_completion(trace, base_scenario())
    second = evaluate_task_completion(trace, base_scenario())

    assert first.model_dump() == second.model_dump()
    restored = json.loads(first.model_dump_json())
    assert restored["evaluator_name"] == "task_completion"
    assert restored["evaluator_version"] == "1.0"
    assert type(first).model_validate_json(first.model_dump_json()) == first
