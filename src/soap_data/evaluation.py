"""Reference-based and judge-label evaluation for generated SOAP notes.

The built-in metrics are dependency-free. BERTScore and biomedical NER are optional,
explicitly configured backends so their model revisions can be recorded in each run.
"""

from __future__ import annotations

import itertools
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io import read_json, read_jsonl, sha256_file, stable_hash, write_json, write_jsonl
from .runtime import token_usage, validate_number

TOKEN_RE = re.compile(r"[\w]+(?:['’][\w]+)?", re.UNICODE)
DOSE_RE = re.compile(
    r"(?<![\w.])(?:\d+(?:\.\d+)?|\.\d+)\s*(?:mcg|µg|μg|ug|mg|g|kg|ml|mL|l|L|units?|IU|mEq|mmol|"
    r"puffs?|tablets?|capsules?)\b",
    re.IGNORECASE,
)
NEGATION_RE = re.compile(
    r"\b(?:no|not|never|deny|denies|denied|without|negative\s+for|non[- ]?existent)\b",
    re.IGNORECASE,
)
JUDGE_CLAIM_LABELS = {"supported", "contradicted", "absent", "unclear", "unassessable"}
JUDGE_FACT_LABELS = {"fully_included", "partly_included", "missing", "unclear", "unassessable"}


def _tokens(text: str) -> list[str]:
    return [match.group(0).casefold() for match in TOKEN_RE.finditer(text)]


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _rouge_n(candidate: list[str], reference: list[str], n: int) -> dict[str, float]:
    cand = Counter(tuple(candidate[i : i + n]) for i in range(max(0, len(candidate) - n + 1)))
    ref = Counter(tuple(reference[i : i + n]) for i in range(max(0, len(reference) - n + 1)))
    overlap = sum((cand & ref).values())
    precision = overlap / sum(cand.values()) if cand else 0.0
    recall = overlap / sum(ref.values()) if ref else 0.0
    return {"precision": precision, "recall": recall, "f1": _f1(precision, recall)}


def _lcs_length(left: list[str], right: list[str]) -> int:
    # O(min(n,m)) memory, with the same exact LCS definition used by ROUGE-L.
    if len(left) < len(right):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, 1):
            current.append(
                previous[index - 1] + 1
                if left_token == right_token
                else max(previous[index], current[-1])
            )
        previous = current
    return previous[-1]


def rouge_scores(candidate_text: str, reference_text: str) -> dict[str, dict[str, float]]:
    candidate, reference = _tokens(candidate_text), _tokens(reference_text)
    lcs = _lcs_length(candidate, reference)
    precision = lcs / len(candidate) if candidate else 0.0
    recall = lcs / len(reference) if reference else 0.0
    return {
        "rouge1": _rouge_n(candidate, reference, 1),
        "rouge2": _rouge_n(candidate, reference, 2),
        "rougeL": {"precision": precision, "recall": recall, "f1": _f1(precision, recall)},
    }


def _entity_set(text: str, model: Any) -> set[str]:
    return {
        entity.text.strip().casefold()
        for entity in model(text).ents
        if entity.text and entity.text.strip()
    }


def entity_overlap(candidate_text: str, reference_text: str, model: Any) -> dict[str, float]:
    return _entity_overlap_scores(
        _entity_set(candidate_text, model), _entity_set(reference_text, model)
    )


def _entity_overlap_scores(candidate: set[str], reference: set[str]) -> dict[str, float]:
    overlap = len(candidate & reference)
    precision = overlap / len(candidate) if candidate else (1.0 if not reference else 0.0)
    recall = overlap / len(reference) if reference else (1.0 if not candidate else 0.0)
    return {"precision": precision, "recall": recall, "f1": _f1(precision, recall)}


def _lexical_overlap(
    candidate_text: str, reference_text: str, pattern: re.Pattern[str]
) -> dict[str, float]:
    candidate = {
        re.sub(r"\s+", "", match.group(0).casefold()) for match in pattern.finditer(candidate_text)
    }
    reference = {
        re.sub(r"\s+", "", match.group(0).casefold()) for match in pattern.finditer(reference_text)
    }
    overlap = len(candidate & reference)
    precision = overlap / len(candidate) if candidate else (1.0 if not reference else 0.0)
    recall = overlap / len(reference) if reference else (1.0 if not candidate else 0.0)
    return {"precision": precision, "recall": recall, "f1": _f1(precision, recall)}


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _bootstrap_difference(
    left: list[tuple[str, float]],
    right: list[tuple[str, float]],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    import random

    left_by_id, right_by_id = dict(left), dict(right)
    ids = sorted(left_by_id.keys() & right_by_id.keys())
    if not ids:
        return {"n": 0, "mean_difference": None, "ci95": None}
    differences = [left_by_id[key] - right_by_id[key] for key in ids]
    rng = random.Random(seed)
    means = [
        statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(resamples)
    ]
    means.sort()
    return {
        "n": len(ids),
        "mean_difference": statistics.mean(differences),
        "ci95": [
            means[int(0.025 * (resamples - 1))],
            means[int(0.975 * (resamples - 1))],
        ],
        "direction": "first_minus_second",
    }


def _bootstrap_macro_difference(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    *,
    metric: str = "rougeL",
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    import random

    left_by_id = {row["example_id"]: row for row in left}
    right_by_id = {row["example_id"]: row for row in right}
    common = sorted(left_by_id.keys() & right_by_id.keys())
    by_dataset: dict[str, list[float]] = defaultdict(list)
    for example_id in common:
        lrow, rrow = left_by_id[example_id], right_by_id[example_id]
        by_dataset[lrow["dataset"]].append(lrow[metric] - rrow[metric])
    if not by_dataset:
        return {"n": 0, "dataset_count": 0, "mean_difference": None, "ci95": None}
    observed = statistics.mean(statistics.mean(values) for values in by_dataset.values())
    rng = random.Random(seed)
    macro_means = []
    for _ in range(resamples):
        dataset_means = [
            statistics.mean(rng.choices(values, k=len(values))) for values in by_dataset.values()
        ]
        macro_means.append(statistics.mean(dataset_means))
    macro_means.sort()
    return {
        "n": len(common),
        "dataset_count": len(by_dataset),
        "mean_difference": observed,
        "ci95": [
            macro_means[int(0.025 * (resamples - 1))],
            macro_means[int(0.975 * (resamples - 1))],
        ],
        "weighting": "equal_weight_per_dataset; resampled conversations within dataset",
        "direction": "first_minus_second",
    }


def _generation_groups(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["method"], row["condition"])].append(row)
    return groups


def _aggregate_rows(
    rows: list[dict[str, Any]],
    *,
    group_keys: tuple[str, ...],
    gpu_hour_usd: float,
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in group_keys)].append(row)
    metrics = (
        "rouge1",
        "rouge2",
        "rougeL",
        "bertscore_f1",
        "entity_f1",
        "dose_f1",
        "negation_marker_f1",
    )
    results = []
    for key, records in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        result = dict(zip(group_keys, key, strict=True))
        result["n"] = len(records)
        note_counts = {row.get("generation_note_count") for row in records}
        if len(note_counts) != 1:
            raise ValueError("Generation note count differs within an aggregate condition")
        result["generation_note_count"] = next(iter(note_counts))
        for metric in metrics:
            scores = [r[metric] for r in records if r.get(metric) is not None]
            result[metric] = statistics.mean(scores) if scores else None
            result[f"{metric}_n"] = len(scores)
        latencies = [r["latency_seconds"] for r in records if r.get("latency_seconds") is not None]
        result["latency_seconds_mean"] = statistics.mean(latencies) if latencies else None
        result["latency_seconds_median"] = statistics.median(latencies) if latencies else None
        result["latency_seconds_p95"] = _p95(latencies)
        gpu_seconds = [r["gpu_seconds"] for r in records if r.get("gpu_seconds") is not None]
        result["gpu_seconds_measured_n"] = len(gpu_seconds)
        result["gpu_measurement_complete"] = len(gpu_seconds) == len(records)
        result["measured_gpu_seconds_subtotal"] = sum(gpu_seconds) if gpu_seconds else None
        result["gpu_seconds_total"] = (
            sum(gpu_seconds) if result["gpu_measurement_complete"] else None
        )
        result["api_cost_usd_total"] = sum(r.get("api_cost_usd", 0.0) for r in records)
        result["total_cost_usd"] = (
            result["gpu_seconds_total"] / 3600 * gpu_hour_usd + result["api_cost_usd_total"]
            if result["gpu_measurement_complete"]
            else None
        )
        results.append(result)
    return results


def _collapse_judgment_repeats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    keys = (
        "judge_model",
        "model_under_test",
        "method",
        "condition",
        "dataset",
        "example_id",
        "candidate_id",
    )
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row)
    collapsed = []
    for key, records in groups.items():
        item = dict(zip(keys, key, strict=True))
        item["repeat_count"] = len(records)
        item["content_verified"] = all(row.get("_content_verified", False) for row in records)
        for metric in (
            "unsupported_claim_rate",
            "completeness",
            "rougeL",
            "entity_f1",
            "total_cost_usd",
            "gpu_seconds",
            "api_cost_usd",
        ):
            item[metric] = _mean(row.get(metric) for row in records)
        collapsed.append(item)
    return collapsed


def _judge_condition_bootstrap(
    rows: list[dict[str, Any]], *, resamples: int, seed: int
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["judge_model"], row["model_under_test"])].append(row)
    reports = []
    for (judge_model, model), model_rows in sorted(grouped.items()):
        conditions = sorted({row["condition"] for row in model_rows})
        for first, second in itertools.combinations(conditions, 2):
            left = [row for row in model_rows if row["condition"] == first]
            right = [row for row in model_rows if row["condition"] == second]
            for metric in ("unsupported_claim_rate", "completeness"):
                left_valid = [row for row in left if row.get(metric) is not None]
                right_valid = [row for row in right if row.get(metric) is not None]
                if not left_valid or not right_valid:
                    continue
                left_by_dataset: dict[str, list[tuple[str, float]]] = defaultdict(list)
                right_by_dataset: dict[str, list[tuple[str, float]]] = defaultdict(list)
                for row in left_valid:
                    left_by_dataset[row["dataset"]].append((row["example_id"], row[metric]))
                for row in right_valid:
                    right_by_dataset[row["dataset"]].append((row["example_id"], row[metric]))
                shared_datasets = sorted(left_by_dataset.keys() & right_by_dataset.keys())
                reports.append(
                    {
                        "judge_model": judge_model,
                        "model": model,
                        "first_condition": first,
                        "second_condition": second,
                        "metric": metric,
                        "by_dataset": {
                            dataset: _bootstrap_difference(
                                left_by_dataset[dataset],
                                right_by_dataset[dataset],
                                resamples=resamples,
                                seed=seed,
                            )
                            for dataset in shared_datasets
                        },
                        "macro_datasets_equal_weight": _bootstrap_macro_difference(
                            left_valid,
                            right_valid,
                            metric=metric,
                            resamples=resamples,
                            seed=seed,
                        ),
                        "interpretation_direction": (
                            "lower_is_better"
                            if metric == "unsupported_claim_rate"
                            else "higher_is_better"
                        ),
                    }
                )
    return reports


def _judge_coverage(
    rows: list[dict[str, Any]], expected_ids: set[str] | None = None
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        grouped[(row["judge_model"], row["model_under_test"], row["condition"])].add(
            row["example_id"]
        )
    return [
        {
            "judge_model": judge,
            "model": model,
            "condition": condition,
            "conversation_count": len(ids),
            "expected_conversation_count": 50,
            "content_verified_count": sum(
                row.get("content_verified", False)
                for row in rows
                if (row["judge_model"], row["model_under_test"], row["condition"])
                == (judge, model, condition)
            ),
            "complete": len(ids) == 50
            and (expected_ids is None or ids == expected_ids)
            and all(
                row.get("unsupported_claim_rate") is not None
                and row.get("completeness") is not None
                and (expected_ids is None or row.get("content_verified", False))
                for row in rows
                if (row["judge_model"], row["model_under_test"], row["condition"])
                == (judge, model, condition)
            ),
        }
        for (judge, model, condition), ids in sorted(grouped.items())
    ]


def _plateau_signals(
    points: list[dict[str, Any]],
    pairwise: list[dict[str, Any]],
    coverage: list[dict[str, Any]],
    *,
    axis: str = "mean_cost_usd",
) -> list[dict[str, Any]]:
    if axis not in {"mean_cost_usd", "generation_note_count"}:
        raise ValueError("Unsupported RQ1 scaling axis")
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for point in points:
        eligible = (
            point.get("cost_measurement_complete", False)
            if axis == "mean_cost_usd"
            else point.get("method") in {"direct", "best_of_n"}
        )
        if point.get(axis) is not None and eligible:
            by_group[(point["judge_model"], point["model"])].append(point)
    comparison_index = {
        (
            row["judge_model"],
            row["model"],
            row["first_condition"],
            row["second_condition"],
            row["metric"],
        ): row["macro_datasets_equal_weight"]
        for row in pairwise
    }
    coverage_index = {
        (row["judge_model"], row["model"], row["condition"]): row["complete"] for row in coverage
    }
    signals = []
    for (judge, model), group in sorted(by_group.items()):
        ordered = sorted(group, key=lambda row: (row[axis], row["condition"]))
        for previous, current in zip(ordered, ordered[1:]):
            first, second = previous["condition"], current["condition"]
            comparisons = {}
            for metric in ("unsupported_claim_rate", "completeness"):
                result = comparison_index.get((judge, model, first, second, metric))
                sign = -1
                if result is None:
                    result = comparison_index.get((judge, model, second, first, metric))
                    sign = 1
                if result is None or result.get("ci95") is None:
                    comparisons[metric] = None
                elif sign == 1:
                    comparisons[metric] = {**result, "direction": "current_minus_previous"}
                else:
                    comparisons[metric] = {
                        **result,
                        "mean_difference": -result["mean_difference"],
                        "ci95": [-result["ci95"][1], -result["ci95"][0]],
                        "direction": "current_minus_previous",
                    }
            full_coverage = coverage_index.get((judge, model, first), False) and coverage_index.get(
                (judge, model, second), False
            )
            unsupported = comparisons["unsupported_claim_rate"]
            completeness = comparisons["completeness"]
            if not full_coverage or unsupported is None or completeness is None:
                signal = "insufficient_judge_coverage_or_intervals"
            else:
                unsupported_improves = unsupported["ci95"][1] < 0
                completeness_improves = completeness["ci95"][0] > 0
                unsupported_unclear = unsupported["ci95"][0] <= 0 <= unsupported["ci95"][1]
                completeness_unclear = completeness["ci95"][0] <= 0 <= completeness["ci95"][1]
                if unsupported_improves and completeness_improves:
                    signal = "both_primary_judge_metrics_improve"
                elif unsupported_unclear and completeness_unclear:
                    signal = "no_detected_incremental_gain"
                else:
                    signal = "mixed_or_uncertain_gain"
            signals.append(
                {
                    "judge_model": judge,
                    "model": model,
                    "previous_condition": first,
                    "current_condition": second,
                    "scaling_axis": axis,
                    "previous_budget": previous[axis],
                    "current_budget": current[axis],
                    "previous_mean_cost_usd": previous.get("mean_cost_usd"),
                    "current_mean_cost_usd": current.get("mean_cost_usd"),
                    "unsupported_claim_rate_delta_current_minus_previous": comparisons[
                        "unsupported_claim_rate"
                    ],
                    "completeness_delta_current_minus_previous": comparisons["completeness"],
                    "signal": signal,
                    "interpretation_limit": "Nominal 95% paired bootstrap intervals are not an "
                    "equivalence test; no detected gain is a plateau signal, not proof.",
                }
            )
    return signals


def _closest_cost_bo_n_comparisons(
    points: list[dict[str, Any]],
    pairwise: list[dict[str, Any]],
    coverage: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for point in points:
        if (
            point.get("aggregation") == "macro_equal_weight_datasets"
            and point.get("mean_cost_usd") is not None
            and point["mean_cost_usd"] > 0
            and point.get("cost_measurement_complete", False)
        ):
            grouped[(point["judge_model"], point["model"])].append(point)
    comparison_index = {
        (
            row["judge_model"],
            row["model"],
            row["first_condition"],
            row["second_condition"],
            row["metric"],
        ): row["macro_datasets_equal_weight"]
        for row in pairwise
    }
    coverage_index = {
        (row["judge_model"], row["model"], row["condition"]): row["complete"] for row in coverage
    }
    results = []
    for (judge, model), model_points in sorted(grouped.items()):
        refinements = [point for point in model_points if point["method"] == "refinement"]
        best_of_n = [point for point in model_points if point["method"] == "best_of_n"]
        for refinement in refinements:
            if not best_of_n:
                continue
            closest = min(
                best_of_n,
                key=lambda point: abs(
                    math.log(point["mean_cost_usd"] / refinement["mean_cost_usd"])
                ),
            )
            metrics = {}
            for metric in ("unsupported_claim_rate", "completeness"):
                comparison = comparison_index.get(
                    (judge, model, closest["condition"], refinement["condition"], metric)
                )
                if comparison is None:
                    reverse = comparison_index.get(
                        (judge, model, refinement["condition"], closest["condition"], metric)
                    )
                    if reverse is None:
                        metrics[metric] = None
                    elif reverse.get("ci95") is None:
                        metrics[metric] = {
                            **reverse,
                            "direction": "best_of_n_minus_refinement",
                        }
                    else:
                        metrics[metric] = {
                            **reverse,
                            "mean_difference": -reverse["mean_difference"],
                            "ci95": [-reverse["ci95"][1], -reverse["ci95"][0]],
                            "direction": "best_of_n_minus_refinement",
                        }
                else:
                    metrics[metric] = {
                        **comparison,
                        "direction": "best_of_n_minus_refinement",
                    }
            results.append(
                {
                    "judge_model": judge,
                    "model": model,
                    "refinement_condition": refinement["condition"],
                    "best_of_n_condition": closest["condition"],
                    "refinement_mean_cost_usd": refinement["mean_cost_usd"],
                    "best_of_n_mean_cost_usd": closest["mean_cost_usd"],
                    "relative_cost_difference_best_of_n_vs_refinement": (
                        closest["mean_cost_usd"] / refinement["mean_cost_usd"] - 1
                    ),
                    "full_judge_coverage": coverage_index.get(
                        (judge, model, refinement["condition"]), False
                    )
                    and coverage_index.get((judge, model, closest["condition"]), False),
                    "paired_macro_metric_differences": metrics,
                    "interpretation": "Closest observed-cost best-of-N condition; not a strict "
                    "matched-cost estimator.",
                }
            )
    return results


def _load_optional_metrics(
    rows: list[dict[str, Any]], *, bertscore_model: str | None, ner_model: str | None
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "bertscore": {"status": "not_requested"},
        "biomedical_ner": {"status": "not_requested"},
    }
    if bertscore_model:
        try:
            from bert_score import score as bert_score
        except ImportError as exc:
            raise RuntimeError("BERTScore requested; install the 'evaluation' extra") from exc
        started = time.monotonic()
        precision, recall, f1 = bert_score(
            [row["generated_note"] for row in rows],
            [row["reference_note"] for row in rows],
            model_type=bertscore_model,
            lang="en",
            verbose=False,
        )
        for row, p, r, value in zip(rows, precision, recall, f1, strict=True):
            row["bertscore_precision"] = float(p)
            row["bertscore_recall"] = float(r)
            row["bertscore_f1"] = float(value)
        info["bertscore"] = {
            "status": "complete",
            "model": bertscore_model,
            "package_version": _package_version("bert-score"),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
    else:
        for row in rows:
            row["bertscore_precision"] = row["bertscore_recall"] = row["bertscore_f1"] = None

    if ner_model:
        from functools import cache

        try:
            import spacy
        except ImportError as exc:
            raise RuntimeError("Biomedical NER requested; install the 'evaluation' extra") from exc
        try:
            nlp = spacy.load(ner_model)
        except OSError as exc:
            raise RuntimeError(f"Could not load configured NER model {ner_model!r}") from exc
        if "ner" not in nlp.pipe_names:
            raise ValueError(
                f"Configured spaCy model {ner_model!r} does not provide an NER pipeline"
            )
        started = time.monotonic()

        @cache
        def entities(text: str) -> set[str]:
            return _entity_set(text, nlp)

        for row in rows:
            entity = _entity_overlap_scores(
                entities(row["generated_note"]), entities(row["reference_note"])
            )
            row["entity_precision"] = entity["precision"]
            row["entity_recall"] = entity["recall"]
            row["entity_f1"] = entity["f1"]
        info["biomedical_ner"] = {
            "status": "complete",
            "model": ner_model,
            "model_version": nlp.meta.get("version"),
            "model_package": nlp.meta.get("name"),
            "spacy_version": _package_version("spacy"),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "unique_texts": entities.cache_info().misses,
            "matching": "case-insensitive exact entity string",
        }
    else:
        for row in rows:
            row["entity_precision"] = row["entity_recall"] = row["entity_f1"] = None
    return info


def _package_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def evaluate_references(
    *,
    inputs_path: Path,
    targets_path: Path,
    metadata_path: Path,
    generated_paths: list[Path],
    output_path: Path,
    bertscore_model: str | None = None,
    ner_model: str | None = None,
    require_proposal_metrics: bool = False,
    resource_metrics_path: Path | None = None,
    judgment_scores_path: Path | None = None,
    gpu_hour_usd: float = 1.0,
    api_input_usd_per_million: float = 0.0,
    api_output_usd_per_million: float = 0.0,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 282,
) -> dict[str, Any]:
    if not generated_paths:
        raise ValueError("At least one generated-note JSONL path is required")
    if gpu_hour_usd < 0 or api_input_usd_per_million < 0 or api_output_usd_per_million < 0:
        raise ValueError("Cost rates cannot be negative")
    for name, value in (
        ("gpu_hour_usd", gpu_hour_usd),
        ("api_input_usd_per_million", api_input_usd_per_million),
        ("api_output_usd_per_million", api_output_usd_per_million),
    ):
        validate_number(value, name)
    if bootstrap_resamples < 100:
        raise ValueError("Use at least 100 bootstrap resamples")
    if require_proposal_metrics and (not bertscore_model or not ner_model):
        raise ValueError(
            "Proposal reference evaluation requires configured BERTScore and biomedical NER models"
        )

    input_rows = read_jsonl(inputs_path)
    target_rows = read_jsonl(targets_path)
    metadata_rows = read_jsonl(metadata_path)
    inputs = {r["example_id"]: r for r in input_rows}
    targets = {r["example_id"]: r for r in target_rows}
    metadata = {r["example_id"]: r for r in metadata_rows}
    if (
        len(inputs) != len(input_rows)
        or len(targets) != len(target_rows)
        or len(metadata) != len(metadata_rows)
    ):
        raise ValueError("Input, target, and metadata files must not contain duplicate example IDs")
    missing_metadata = inputs.keys() - metadata.keys()
    if missing_metadata:
        raise ValueError(f"Evaluation metadata is missing IDs: {sorted(missing_metadata)[:10]}")
    if set(inputs) != set(targets):
        raise ValueError("Evaluation inputs and targets must have exactly the same IDs")
    if not inputs:
        raise ValueError("Evaluation inputs must not be empty")
    expected_judge_ids = {
        example_id
        for example_id in inputs
        if metadata[example_id].get("study", {}).get("judge_subset") is True
    }
    study_partitions = {
        metadata[example_id].get("study", {}).get("partition")
        for example_id in inputs
        if example_id in metadata
    }
    if study_partitions == {"evaluation"} and len(inputs) != 364:
        raise ValueError(
            "RQ1 reference evaluation must use all 364 frozen evaluation conversations"
        )
    expected_dataset_counts = Counter(
        metadata[example_id].get("source", {}).get("dataset") or example_id.split(":", 1)[0]
        for example_id in inputs
    )
    resource_metrics = {}
    used_resource_metrics = set()
    if resource_metrics_path is not None:
        for record in read_jsonl(resource_metrics_path):
            key = (
                record.get("example_id"),
                record.get("model", "unknown"),
                record.get("condition", record.get("method", "direct")),
            )
            if key in resource_metrics:
                raise ValueError(f"Duplicate resource metric row: {key}")
            gpu_seconds = record.get("gpu_seconds")
            validate_number(gpu_seconds, f"Resource gpu_seconds: {key}")
            resource_metrics[key] = gpu_seconds

    joined: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for path in generated_paths:
        for row in read_jsonl(path):
            example_id = row.get("example_id")
            if example_id not in inputs or example_id not in targets or example_id not in metadata:
                raise ValueError(
                    f"Generated example ID is not in the frozen cohort: {example_id!r}"
                )
            if row.get("status") != "success" or not isinstance(row.get("generated_note"), str):
                raise ValueError(f"Generation row is unsuccessful or has no note: {example_id}")
            if not row["generated_note"].strip():
                raise ValueError(f"Generated note is empty: {example_id}")
            if row.get("finish_reason") in {"length", "max_tokens", "content_filter"}:
                raise ValueError(f"Generated note is truncated or filtered: {example_id}")
            if row.get("input_sha256") and row["input_sha256"] != stable_hash(
                inputs[example_id]["conversation"]["raw_text"]
            ):
                raise ValueError(f"Generated note input hash does not match cohort: {example_id}")
            model_name = row.get("model", "unknown")
            method = row.get("method", "direct")
            condition = row.get("condition", method)
            key = (example_id, model_name, condition)
            if key in seen:
                raise ValueError(f"Duplicate generated note for example/model/condition: {key}")
            seen.add(key)
            ref = targets[example_id].get("reference_note", {}).get("raw_text")
            if not isinstance(ref, str) or not ref.strip():
                raise ValueError(f"Reference note is empty: {example_id}")
            source = metadata[example_id].get("source", {})
            study = metadata[example_id].get("study", {})
            gpu_seconds = row.get("gpu_seconds")
            if key in resource_metrics:
                used_resource_metrics.add(key)
                if gpu_seconds is not None and gpu_seconds != resource_metrics[key]:
                    raise ValueError(f"Conflicting GPU seconds for generated note: {key}")
                gpu_seconds = resource_metrics[key]
            if gpu_seconds is not None:
                validate_number(gpu_seconds, f"Generated gpu_seconds: {key}")
            if row.get("latency_seconds") is not None:
                validate_number(row["latency_seconds"], f"Generated latency: {key}")
            # Auxiliary token usage can describe a local smoke model. Bill only explicitly
            # identified API usage, or the explicit API cost saved by the RQ1 runner.
            auxiliary_usage = token_usage(row.get("auxiliary_api_usage"))
            if row.get("auxiliary_token_usage") is not None:
                token_usage(row["auxiliary_token_usage"])
            api_input_tokens = auxiliary_usage.get("input_tokens", 0) or 0
            api_output_tokens = auxiliary_usage.get("output_tokens", 0) or 0
            item = {
                "example_id": example_id,
                "dataset": source.get("dataset", row.get("dataset", "unknown")),
                "source_subtype": (source.get("dataset_metadata") or {}).get("subset"),
                "source_split": source.get("source_split"),
                "reporting_groups": study.get("reporting_groups", []),
                "judge_subset": bool(study.get("judge_subset", False)),
                "model": model_name,
                "method": method,
                "condition": condition,
                "candidate_id": row.get("candidate_id") or f"{model_name}::{condition}",
                "generation_note_count": row.get("generation_note_count"),
                "budget_basis": row.get("budget_basis"),
                "decoding": row.get("decoding", "standard"),
                "rq1_runner_version": row.get("rq1_runner_version"),
                "latency_measurement": row.get("latency_measurement"),
                "generated_note": row["generated_note"],
                "reference_note": ref,
                "latency_seconds": row.get("latency_seconds"),
                "gpu_seconds": gpu_seconds,
                "api_cost_usd": row.get(
                    "auxiliary_api_cost_usd",
                    api_input_tokens * api_input_usd_per_million / 1_000_000
                    + api_output_tokens * api_output_usd_per_million / 1_000_000,
                ),
            }
            count = item["generation_note_count"]
            if count is not None and (type(count) is not int or count < 1):
                raise ValueError("generation_note_count must be a positive integer")
            validate_number(item["api_cost_usd"], f"Auxiliary API cost: {key}")
            scores = rouge_scores(item["generated_note"], ref)
            for metric, values in scores.items():
                item[f"{metric}_precision"] = values["precision"]
                item[f"{metric}_recall"] = values["recall"]
                item[metric] = values["f1"]
            for prefix, values in (
                ("dose", _lexical_overlap(item["generated_note"], ref, DOSE_RE)),
                (
                    "negation_marker",
                    _lexical_overlap(item["generated_note"], ref, NEGATION_RE),
                ),
            ):
                item[f"{prefix}_precision"] = values["precision"]
                item[f"{prefix}_recall"] = values["recall"]
                item[f"{prefix}_f1"] = values["f1"]
            joined.append(item)

    if not joined:
        raise ValueError("Generated files contain no notes")

    unused_resource_metrics = resource_metrics.keys() - used_resource_metrics
    if unused_resource_metrics:
        raise ValueError(
            "Resource metrics contain rows with no matching generated note: "
            f"{sorted(unused_resource_metrics)[:10]}"
        )

    optional_info = _load_optional_metrics(
        joined, bertscore_model=bertscore_model, ner_model=ner_model
    )
    for row in joined:
        row["total_cost_usd"] = (
            row["gpu_seconds"] / 3600 * gpu_hour_usd + row["api_cost_usd"]
            if row["gpu_seconds"] is not None
            else None
        )
    judge_scores = read_jsonl(judgment_scores_path) if judgment_scores_path is not None else []
    joined_by_candidate = {(row["example_id"], row["candidate_id"]): row for row in joined}
    if len(joined_by_candidate) != len(joined):
        raise ValueError("Candidate IDs must be unique within each conversation")
    seen_judgments = set()
    score_evidence = {}
    if judge_scores:
        for row in judge_scores:
            key = (row.get("example_id"), row.get("candidate_id"))
            if key not in joined_by_candidate:
                raise ValueError(f"Judge score does not match a generated candidate: {key}")
            generated_row = joined_by_candidate[key]
            repeat = row.get("repeat", 1)
            if (
                type(repeat) is not int
                or repeat < 1
                or not isinstance(row.get("judge_model"), str)
                or not row["judge_model"]
            ):
                raise ValueError("Judge scores require a judge_model and positive integer repeat")
            judgment_key = (*key, row["judge_model"], repeat)
            if judgment_key in seen_judgments:
                raise ValueError(f"Duplicate scored judgment: {judgment_key}")
            seen_judgments.add(judgment_key)
            if row.get("evidence_sha256") is not None:
                evidence_hash = row["evidence_sha256"]
                if not isinstance(evidence_hash, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", evidence_hash
                ):
                    raise ValueError("Scored evidence_sha256 must be a SHA-256 hex digest")
                if score_evidence.setdefault(key, evidence_hash) != evidence_hash:
                    raise ValueError(
                        "Scored judgments use different evidence for the same candidate"
                    )
            if expected_judge_ids and row["example_id"] not in expected_judge_ids:
                raise ValueError("Judge scores include a conversation outside the frozen subset")
            if row.get("model_under_test", generated_row["model"]) != generated_row["model"]:
                raise ValueError(f"Judge score model does not match generated candidate: {key}")
            for field in ("method", "condition"):
                if row.get(field, generated_row[field]) != generated_row[field]:
                    raise ValueError(
                        f"Judge score {field} does not match generated candidate: {key}"
                    )
                row[field] = generated_row[field]
            for field, expected in (
                ("candidate_note_sha256", stable_hash(generated_row["generated_note"])),
                (
                    "input_sha256",
                    stable_hash(inputs[row["example_id"]]["conversation"]["raw_text"]),
                ),
            ):
                if row.get(field) is not None and row[field] != expected:
                    raise ValueError(f"Stale judge score {field} for candidate: {key}")
            row["_content_verified"] = bool(
                row.get("candidate_note_sha256")
                and row.get("input_sha256")
                and row.get("evidence_sha256")
            )
            for metric in ("unsupported_claim_rate", "completeness"):
                if row.get(metric) is not None:
                    validate_number(row[metric], metric, maximum=1)
            row["model_under_test"] = generated_row["model"]
            row["dataset"] = generated_row["dataset"]
            row["total_cost_usd"] = generated_row["total_cost_usd"]
            row["rougeL"] = generated_row["rougeL"]
            row["entity_f1"] = generated_row.get("entity_f1")

    by_dataset = _aggregate_rows(
        joined,
        group_keys=("model", "method", "condition", "dataset"),
        gpu_hour_usd=gpu_hour_usd,
    )
    by_reporting_group = []
    for row in joined:
        for group in row["reporting_groups"]:
            by_reporting_group.append({**row, "reporting_group": group})
    reporting_aggregates = _aggregate_rows(
        by_reporting_group,
        group_keys=("model", "method", "condition", "reporting_group"),
        gpu_hour_usd=gpu_hour_usd,
    )
    overall_aggregates = _aggregate_rows(
        joined,
        group_keys=("model", "method", "condition"),
        gpu_hour_usd=gpu_hour_usd,
    )
    dataset_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in by_dataset:
        dataset_groups[(row["model"], row["method"], row["condition"])].append(row)
    macro_aggregates = []
    for (model_name, method, condition), records in sorted(dataset_groups.items()):
        macro_aggregates.append(
            {
                "model": model_name,
                "method": method,
                "condition": condition,
                "dataset_count": len(records),
                "generation_note_count": records[0].get("generation_note_count"),
                **{
                    metric: _mean(record.get(metric) for record in records)
                    for metric in (
                        "rouge1",
                        "rouge2",
                        "rougeL",
                        "bertscore_f1",
                        "entity_f1",
                        "dose_f1",
                        "negation_marker_f1",
                    )
                },
            }
        )

    candidate_judge_scores = _collapse_judgment_repeats(judge_scores)
    cost_quality_groups: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(
        list
    )
    for row in candidate_judge_scores:
        cost_quality_groups[
            (
                row["judge_model"],
                row["model_under_test"],
                row["method"],
                row["condition"],
                row["dataset"],
            )
        ].append(row)
    costs_by_condition_dataset: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    condition_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in joined:
        costs_by_condition_dataset[(row["model"], row["condition"], row["dataset"])].append(row)
        condition_ids[(row["model"], row["condition"])].add(row["example_id"])
    condition_coverage = []
    for model_name, condition in sorted(condition_ids):
        counts_by_dataset = Counter(
            row["dataset"]
            for row in joined
            if row["model"] == model_name and row["condition"] == condition
        )
        condition_rows = [
            row for row in joined if row["model"] == model_name and row["condition"] == condition
        ]
        condition_coverage.append(
            {
                "model": model_name,
                "condition": condition,
                "conversation_count": len(condition_ids[(model_name, condition)]),
                "expected_conversation_count": len(inputs),
                "complete_conversation_coverage": condition_ids[(model_name, condition)]
                == set(inputs),
                "measured_gpu_seconds_count": sum(
                    row["gpu_seconds"] is not None for row in condition_rows
                ),
                "complete_gpu_measurement": len(condition_rows) == len(inputs)
                and all(row["gpu_seconds"] is not None for row in condition_rows),
                "conversation_count_by_dataset": dict(sorted(counts_by_dataset.items())),
            }
        )
    dataset_cost_quality_points = []
    for (judge_model, model_name, method, condition, dataset), records in sorted(
        cost_quality_groups.items()
    ):
        full_cost_rows = costs_by_condition_dataset[(model_name, condition, dataset)]
        note_counts = {row["generation_note_count"] for row in full_cost_rows}
        if len(note_counts) != 1:
            raise ValueError("Generation note count differs within a model condition")
        measured_cost_rows = [row for row in full_cost_rows if row["gpu_seconds"] is not None]
        costs = [row["total_cost_usd"] for row in measured_cost_rows]
        cost_complete = (
            len(measured_cost_rows) == len(full_cost_rows) == expected_dataset_counts[dataset]
        )
        sensitivity_costs = {
            rate: [
                row["gpu_seconds"] / 3600 * rate + (row.get("api_cost_usd") or 0.0)
                for row in measured_cost_rows
            ]
            for rate in (0.5, 2.0)
        }
        dataset_cost_quality_points.append(
            {
                "aggregation": "dataset",
                "judge_model": judge_model,
                "model": model_name,
                "method": method,
                "condition": condition,
                "dataset": dataset,
                "generation_note_count": next(iter(note_counts)),
                "n": len(records),
                "cost_cohort_n": len(full_cost_rows),
                "cost_cohort_expected_n": expected_dataset_counts[dataset],
                "measured_cost_n": len(measured_cost_rows),
                "cost_measurement_complete": cost_complete,
                "measured_subset_mean_cost_usd": statistics.mean(costs) if costs else None,
                "mean_cost_usd": statistics.mean(costs) if cost_complete else None,
                "mean_cost_usd_gpu_hour_0_50": (
                    statistics.mean(sensitivity_costs[0.5]) if cost_complete else None
                ),
                "mean_cost_usd_gpu_hour_2_00": (
                    statistics.mean(sensitivity_costs[2.0]) if cost_complete else None
                ),
                "unsupported_claim_rate": _mean(r.get("unsupported_claim_rate") for r in records),
                "completeness": _mean(r.get("completeness") for r in records),
                "mean_rougeL": _mean(r.get("rougeL") for r in records),
                "mean_biomedical_entity_f1": _mean(r.get("entity_f1") for r in records),
            }
        )
    macro_cost_groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for point in dataset_cost_quality_points:
        macro_cost_groups[
            (point["judge_model"], point["model"], point["method"], point["condition"])
        ].append(point)
    macro_cost_quality_points = []
    for (judge_model, model_name, method, condition), points in sorted(macro_cost_groups.items()):
        note_counts = {point["generation_note_count"] for point in points}
        if len(note_counts) != 1:
            raise ValueError("Generation note count differs across datasets for a condition")
        cost_complete = (
            len(points) == len(expected_dataset_counts)
            and sum(point["cost_cohort_expected_n"] for point in points) == len(inputs)
            and all(point["cost_measurement_complete"] for point in points)
        )
        macro_cost_quality_points.append(
            {
                "aggregation": "macro_equal_weight_datasets",
                "judge_model": judge_model,
                "model": model_name,
                "method": method,
                "condition": condition,
                "generation_note_count": next(iter(note_counts)),
                "dataset_count": len(points),
                "n": sum(point["n"] for point in points),
                "cost_cohort_n": sum(point["cost_cohort_n"] for point in points),
                "cost_cohort_expected_n": len(inputs),
                "measured_cost_n": sum(point["measured_cost_n"] for point in points),
                "cost_measurement_complete": cost_complete,
                **{
                    key: _mean(point.get(key) for point in points)
                    if cost_complete or not key.startswith("mean_cost_usd")
                    else None
                    for key in (
                        "mean_cost_usd",
                        "mean_cost_usd_gpu_hour_0_50",
                        "mean_cost_usd_gpu_hour_2_00",
                        "unsupported_claim_rate",
                        "completeness",
                        "mean_rougeL",
                        "mean_biomedical_entity_f1",
                    )
                },
            }
        )
    cost_quality_points = dataset_cost_quality_points + macro_cost_quality_points
    judge_pairwise_bootstrap = _judge_condition_bootstrap(
        candidate_judge_scores, resamples=bootstrap_resamples, seed=bootstrap_seed
    )
    judge_coverage = _judge_coverage(candidate_judge_scores, expected_judge_ids or None)
    plateau_signals = _plateau_signals(
        macro_cost_quality_points,
        judge_pairwise_bootstrap,
        judge_coverage,
    )
    note_count_signals = _plateau_signals(
        macro_cost_quality_points,
        judge_pairwise_bootstrap,
        judge_coverage,
        axis="generation_note_count",
    )
    closest_cost_bo_n_comparisons = _closest_cost_bo_n_comparisons(
        macro_cost_quality_points,
        judge_pairwise_bootstrap,
        judge_coverage,
    )

    paired: list[dict[str, Any]] = []
    grouped = _generation_groups(joined)
    conditions = sorted({(model, condition) for model, _, condition in grouped})
    paired_reference_metrics = (
        "rouge1",
        "rouge2",
        "rougeL",
        "bertscore_f1",
        "entity_f1",
        "dose_f1",
        "negation_marker_f1",
    )
    for model_name in sorted({m for m, _ in conditions}):
        model_conditions = sorted(c for m, c in conditions if m == model_name)
        for first, second in itertools.combinations(model_conditions, 2):
            for metric in paired_reference_metrics:
                left_rows = [
                    r
                    for r in joined
                    if r["model"] == model_name
                    and r["condition"] == first
                    and r.get(metric) is not None
                ]
                right_rows = [
                    r
                    for r in joined
                    if r["model"] == model_name
                    and r["condition"] == second
                    and r.get(metric) is not None
                ]
                if not left_rows or not right_rows:
                    continue
                by_dataset_left: dict[str, list[tuple[str, float]]] = defaultdict(list)
                by_dataset_right: dict[str, list[tuple[str, float]]] = defaultdict(list)
                for row in left_rows:
                    by_dataset_left[row["dataset"]].append((row["example_id"], row[metric]))
                for row in right_rows:
                    by_dataset_right[row["dataset"]].append((row["example_id"], row[metric]))
                paired.append(
                    {
                        "model": model_name,
                        "first_condition": first,
                        "second_condition": second,
                        "metric": metric,
                        "by_dataset": {
                            dataset: _bootstrap_difference(
                                by_dataset_left[dataset],
                                by_dataset_right[dataset],
                                resamples=bootstrap_resamples,
                                seed=bootstrap_seed,
                            )
                            for dataset in sorted(by_dataset_left.keys() & by_dataset_right.keys())
                        },
                        "macro_datasets_equal_weight": _bootstrap_macro_difference(
                            left_rows,
                            right_rows,
                            metric=metric,
                            resamples=bootstrap_resamples,
                            seed=bootstrap_seed,
                        ),
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    per_example_path = output_path.with_suffix(output_path.suffix + ".examples.jsonl")
    write_jsonl(per_example_path, joined)
    report = {
        "evaluation_version": 3,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "input_path": str(inputs_path.resolve()),
            "input_sha256": sha256_file(inputs_path),
            "targets_path": str(targets_path.resolve()),
            "targets_sha256": sha256_file(targets_path),
            "metadata_path": str(metadata_path.resolve()),
            "metadata_sha256": sha256_file(metadata_path),
            "resource_metrics": (
                {
                    "path": str(resource_metrics_path.resolve()),
                    "sha256": sha256_file(resource_metrics_path),
                    "measured_rows": len(resource_metrics),
                }
                if resource_metrics_path is not None
                else None
            ),
            "judgment_scores": (
                {
                    "path": str(judgment_scores_path.resolve()),
                    "sha256": sha256_file(judgment_scores_path),
                }
                if judgment_scores_path is not None
                else None
            ),
            "generated": [
                {"path": str(path.resolve()), "sha256": sha256_file(path)}
                for path in generated_paths
            ],
        },
        "selection": {
            "generated_note_count": len(joined),
            "unique_conversation_count": len({r["example_id"] for r in joined}),
            "cohort_size": len(inputs),
            "is_full_cohort": all(
                row["complete_conversation_coverage"] for row in condition_coverage
            ),
        },
        "condition_coverage": condition_coverage,
        "metric_definitions": {
            "rouge": "case-insensitive Unicode word tokens; ROUGE-1/2/L F1",
            "bertscore": "optional configured model; precision, recall, and F1",
            "biomedical_entity_overlap": "optional configured NER model; exact case-insensitive "
            "entity-string overlap",
            "dose_overlap": "exact normalized lexical dose/unit overlap; supplementary and not a "
            "medication correctness test",
            "negation_marker_overlap": "exact lexical marker overlap; supplementary and not a "
            "negation-scope correctness test",
            "latency": "Protocol v5 records independent request durations excluding local queue "
            "wait; RQ1 final-note latency reconstructs dependent stages and the maximum parallel "
            "candidate duration. Older input files may retain legacy stage-completion timing.",
            "cost": "GPU seconds x configured GPU-hour rate plus auxiliary API charges; null if "
            "GPU seconds are missing",
            "generation_note_count": "Generator notes charged to a condition: direct=1, "
            "refinement=2, best-of-N=N including the shared first draft. Excludes auxiliary "
            "feedback/reranking responses. This is not a dollar-cost multiple.",
        },
        "cost_rates": {
            "gpu_hour_usd": gpu_hour_usd,
            "api_input_usd_per_million_tokens": api_input_usd_per_million,
            "api_output_usd_per_million_tokens": api_output_usd_per_million,
        },
        "optional_metrics": optional_info,
        "proposal_reference_metric_bundle_complete": all(
            optional_info[key]["status"] == "complete" for key in ("bertscore", "biomedical_ner")
        ),
        "per_example_path": str(per_example_path.resolve()),
        "aggregates_by_dataset": by_dataset,
        "aggregates_by_reporting_group": reporting_aggregates,
        "aggregates_overall": overall_aggregates,
        "macro_averages_equal_weight_by_dataset": macro_aggregates,
        "cost_quality_points_by_judge": cost_quality_points,
        "gpu_hour_cost_sensitivity_rates": sorted({0.5, 2.0, float(gpu_hour_usd)}),
        "paired_bootstrap_rougeL": [row for row in paired if row["metric"] == "rougeL"],
        "paired_bootstrap_reference_metrics": paired,
        "paired_bootstrap_judge_metrics": judge_pairwise_bootstrap,
        "judge_subset_coverage": judge_coverage,
        "unverified_judge_score_count": sum(
            not row.get("_content_verified", False) for row in judge_scores
        ),
        "rq1_incremental_gain_signals_by_measured_cost": plateau_signals,
        "rq1_incremental_gain_signals_by_generated_note_count": note_count_signals,
        "rq1_note_count_signal_method": "Direct and best-of-N are sorted by generated-note "
        "count (1, 2, 4, 8). Adjacent paired judge differences assess incremental gain; "
        "refinement is a separate two-note condition. No GPU cost measurement is required.",
        "rq1_closest_best_of_n_to_refinement_by_actual_cost": closest_cost_bo_n_comparisons,
        "rq1_signal_method": "Conditions are sorted by observed mean cost; adjacent paired "
        "differences use nominal 95% bootstrap intervals for unsupported-claim rate and "
        "completeness. A no-detected-gain signal is not an equivalence claim.",
        "bootstrap": {"resamples": bootstrap_resamples, "seed": bootstrap_seed},
    }
    write_json(output_path, report)
    return {
        "report_path": str(output_path.resolve()),
        "per_example_path": str(per_example_path.resolve()),
        "evaluated_notes": len(joined),
        "full_cohort": report["selection"]["is_full_cohort"],
        "aggregates": len(by_dataset),
        "optional_metrics": optional_info,
    }


def validate_judge_record(record: dict[str, Any]) -> None:
    required = ("example_id", "candidate_id", "judge_model")
    if any(not isinstance(record.get(key), str) or not record[key] for key in required):
        raise ValueError(f"Judge record must include {', '.join(required)}")
    token_usage(record.get("judge_api_usage"))
    if type(record.get("repeat", 1)) is not int or record.get("repeat", 1) < 1:
        raise ValueError("Judge repeat must be a positive integer")
    for field in ("candidate_note_sha256", "input_sha256", "evidence_sha256"):
        if record.get(field) is not None and (
            not isinstance(record[field], str) or not re.fullmatch(r"[0-9a-f]{64}", record[field])
        ):
            raise ValueError(f"{field} must be a SHA-256 hex digest")
    api_cost = record.get("judge_api_cost_usd", 0.0)
    if not isinstance(api_cost, (int, float)) or not math.isfinite(api_cost) or api_cost < 0:
        raise ValueError("judge_api_cost_usd must be a finite non-negative number")
    for field, id_field, allowed in (
        ("claim_labels", "claim_id", JUDGE_CLAIM_LABELS),
        ("fact_labels", "fact_id", JUDGE_FACT_LABELS),
    ):
        if field not in record:
            raise ValueError(f"Judge record must include {field}")
        labels = record[field]
        if not isinstance(labels, list):
            raise ValueError(f"{field} must be a list")
        identifiers = []
        for item in labels:
            if isinstance(item, dict):
                identifier = item.get(id_field)
                if not isinstance(identifier, str) or not identifier:
                    raise ValueError(f"{field} entries must include a non-empty {id_field}")
                identifiers.append(identifier)
        if len(set(identifiers)) != len(identifiers):
            raise ValueError(f"{field} contains duplicate IDs")
        for label in labels:
            value = label.get("label") if isinstance(label, dict) else label
            if not isinstance(value, str) or value not in allowed:
                raise ValueError(f"Invalid {field} label: {value!r}")


def score_judgments(
    judgment_paths: list[Path],
    output_path: Path,
    *,
    require_full_subset: bool = False,
    judge_subset_path: Path | None = None,
) -> dict[str, Any]:
    """Validate structured labels and compute the proposal's claim/fact scores."""
    if not judgment_paths:
        raise ValueError("At least one judge-output JSONL path is required")
    expected_ids = None
    if judge_subset_path is not None:
        selection = read_json(judge_subset_path)
        selected_ids = selection.get("example_ids") if isinstance(selection, dict) else selection
        if (
            not isinstance(selected_ids, list)
            or len(selected_ids) != 50
            or len(set(selected_ids)) != 50
        ):
            raise ValueError("Scoring requires the frozen 50-conversation judge subset")
        expected_ids = set(selected_ids)
    if require_full_subset and expected_ids is None:
        raise ValueError("Full-subset scoring requires the frozen judge-subset file")
    scored = []
    keys = set()
    evidence_by_candidate = {}
    configuration_by_candidate = {}
    for path in judgment_paths:
        for record in read_jsonl(path):
            validate_judge_record(record)
            if expected_ids is not None and record["example_id"] not in expected_ids:
                raise ValueError("Judge result includes an ID outside the frozen judge subset")
            key = (
                record["example_id"],
                record["candidate_id"],
                record["judge_model"],
                record.get("repeat", 1),
            )
            if key in keys:
                raise ValueError(f"Duplicate judge result: {key}")
            keys.add(key)
            candidate_key = (record["example_id"], record["candidate_id"])
            configuration = tuple(
                record.get(field)
                for field in (
                    "model_under_test",
                    "method",
                    "condition",
                    "candidate_note_sha256",
                    "input_sha256",
                )
            )
            previous_configuration = configuration_by_candidate.setdefault(
                candidate_key, configuration
            )
            if previous_configuration != configuration:
                raise ValueError("Judge records disagree on candidate configuration or content")
            if record.get("evidence_sha256"):
                previous = evidence_by_candidate.setdefault(
                    candidate_key, record["evidence_sha256"]
                )
                if previous != record["evidence_sha256"]:
                    raise ValueError("Judges must use identical shared evidence for each candidate")
            claims = [x.get("label") if isinstance(x, dict) else x for x in record["claim_labels"]]
            facts = [x.get("label") if isinstance(x, dict) else x for x in record["fact_labels"]]
            assessable_claims = [x for x in claims if x in {"supported", "contradicted", "absent"}]
            assessable_facts = [
                x for x in facts if x in {"fully_included", "partly_included", "missing"}
            ]
            scored.append(
                {
                    "example_id": record["example_id"],
                    "candidate_id": record["candidate_id"],
                    "judge_model": record["judge_model"],
                    "model_under_test": record.get("model_under_test", "unknown"),
                    "method": record.get("method", "unknown"),
                    "condition": record.get("condition", record.get("method", "unknown")),
                    "repeat": record.get("repeat", 1),
                    "dataset": record.get("dataset", "unknown"),
                    "candidate_note_sha256": record.get("candidate_note_sha256"),
                    "input_sha256": record.get("input_sha256"),
                    "evidence_sha256": record.get("evidence_sha256"),
                    "judge_api_usage": token_usage(record.get("judge_api_usage")),
                    "judge_api_cost_usd": record.get("judge_api_cost_usd", 0.0),
                    "claim_count": len(claims),
                    "assessable_claim_count": len(assessable_claims),
                    "unsupported_claim_rate": (
                        sum(x in {"contradicted", "absent"} for x in assessable_claims)
                        / len(assessable_claims)
                        if assessable_claims
                        else None
                    ),
                    "contradiction_rate": (
                        assessable_claims.count("contradicted") / len(assessable_claims)
                        if assessable_claims
                        else None
                    ),
                    "absent_claim_rate": (
                        assessable_claims.count("absent") / len(assessable_claims)
                        if assessable_claims
                        else None
                    ),
                    "unclear_claim_count": claims.count("unclear"),
                    "unassessable_claim_count": claims.count("unassessable"),
                    "fact_count": len(facts),
                    "assessable_fact_count": len(assessable_facts),
                    "completeness": (
                        assessable_facts.count("fully_included") / len(assessable_facts)
                        if assessable_facts
                        else None
                    ),
                    "partial_fact_rate": (
                        assessable_facts.count("partly_included") / len(assessable_facts)
                        if assessable_facts
                        else None
                    ),
                    "missing_fact_rate": (
                        assessable_facts.count("missing") / len(assessable_facts)
                        if assessable_facts
                        else None
                    ),
                    "unclear_fact_count": facts.count("unclear"),
                    "unassessable_fact_count": facts.count("unassessable"),
                    "_claim_labels": {
                        (
                            item.get("claim_id", str(index))
                            if isinstance(item, dict)
                            else str(index)
                        ): label
                        for index, (item, label) in enumerate(
                            zip(record["claim_labels"], claims), 1
                        )
                    },
                    "_fact_labels": {
                        (
                            item.get("fact_id", str(index))
                            if isinstance(item, dict)
                            else str(index)
                        ): label
                        for index, (item, label) in enumerate(zip(record["fact_labels"], facts), 1)
                    },
                }
            )
    if not scored:
        raise ValueError("Judge output files contain no judgment records")
    rows_path = output_path.with_suffix(output_path.suffix + ".examples.jsonl")
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        grouped[(row["judge_model"], row["repeat"])].append(row)
    aggregates = []
    for (judge_model, repeat), rows in sorted(grouped.items()):
        aggregates.append(
            {
                "judge_model": judge_model,
                "repeat": repeat,
                "n": len(rows),
                "unsupported_claim_rate": _mean(row["unsupported_claim_rate"] for row in rows),
                "completeness": _mean(row["completeness"] for row in rows),
                "judge_api_input_tokens": sum(
                    row.get("judge_api_usage", {}).get("input_tokens", 0) for row in rows
                ),
                "judge_api_output_tokens": sum(
                    row.get("judge_api_usage", {}).get("output_tokens", 0) for row in rows
                ),
                "judge_api_cost_usd_total": sum(row.get("judge_api_cost_usd", 0.0) for row in rows),
            }
        )
    coverage: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for row in scored:
        coverage[(row["judge_model"], row["candidate_id"], row["repeat"])].add(row["example_id"])
    coverage_rows = [
        {
            "judge_model": judge,
            "candidate_id": candidate,
            "repeat": repeat,
            "conversation_count": len(example_ids),
            "expected_conversation_count": 50,
            "membership_verified": expected_ids is not None,
            "complete": expected_ids is not None and example_ids == expected_ids,
        }
        for (judge, candidate, repeat), example_ids in sorted(coverage.items())
    ]
    if require_full_subset and any(not row["complete"] for row in coverage_rows):
        incomplete = [row for row in coverage_rows if not row["complete"]]
        raise ValueError(
            "Judge result does not cover the full 50-conversation subset for every candidate: "
            f"{incomplete[:10]}"
        )
    agreement = _judge_agreement(scored)
    for row in scored:
        row.pop("_claim_labels", None)
        row.pop("_fact_labels", None)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows_path, scored)
    report = {
        "evaluation_version": 2,
        "score_definitions": {
            "unsupported_claim_rate": "contradicted + absent / supported + contradicted + absent; "
            "lower is better",
            "completeness": "fully included / fully included + partly included + missing; "
            "higher is better",
            "unclear": "reported separately and excluded from assessable denominators",
        },
        "judge_result_count": len(scored),
        "coverage_by_candidate": coverage_rows,
        "full_frozen_subset_coverage": bool(coverage_rows)
        and all(row["complete"] for row in coverage_rows),
        "examples_path": str(rows_path.resolve()),
        "aggregates": aggregates,
        "agreement": agreement,
    }
    write_json(output_path, report)
    return {"report_path": str(output_path.resolve()), "judge_results": len(scored)}


def _mean(values: Any) -> float | None:
    found = [value for value in values if value is not None]
    return statistics.mean(found) if found else None


def _cohen_kappa(left: list[str], right: list[str]) -> float | None:
    if not left:
        return None
    categories = set(left) | set(right)
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / len(left)
    expected = sum(left.count(label) * right.count(label) for label in categories) / (
        len(left) ** 2
    )
    return (observed - expected) / (1 - expected) if expected != 1 else None


def _judge_agreement(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare aligned labels, each score separately, and rankings across conditions."""
    judges = sorted({row["judge_model"] for row in rows})
    pairwise = []
    for first, second in itertools.combinations(judges, 2):
        by_judge = {
            judge: {
                (row["example_id"], row["candidate_id"], row["repeat"]): row
                for row in rows
                if row["judge_model"] == judge
            }
            for judge in (first, second)
        }
        left, right = by_judge[first], by_judge[second]
        shared = sorted(left.keys() & right.keys())
        result = {"judge_a": first, "judge_b": second, "shared_candidate_ratings": len(shared)}
        for kind in ("claim", "fact"):
            labels_a, labels_b = [], []
            for key in shared:
                a_labels, b_labels = left[key][f"_{kind}_labels"], right[key][f"_{kind}_labels"]
                if a_labels.keys() != b_labels.keys():
                    raise ValueError("Judge comparisons require identical claim/fact IDs")
                for label_id in sorted(a_labels):
                    labels_a.append(a_labels[label_id])
                    labels_b.append(b_labels[label_id])
            result[f"{kind}_label_count"] = len(labels_a)
            result[f"{kind}_label_agreement"] = (
                statistics.mean(a == b for a, b in zip(labels_a, labels_b, strict=True))
                if labels_a
                else None
            )
            result[f"{kind}_label_cohen_kappa"] = _cohen_kappa(labels_a, labels_b)
        for metric, label in (
            ("unsupported_claim_rate", "unsupported_rate"),
            ("completeness", "completeness"),
        ):
            metric_keys = [
                key
                for key in shared
                if left[key][metric] is not None and right[key][metric] is not None
            ]
            result[f"{label}_spearman"] = _spearman(
                [left[key][metric] for key in metric_keys],
                [right[key][metric] for key in metric_keys],
            )
        pairwise.append(result)

    repeats_by_candidate: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        repeats_by_candidate[(row["judge_model"], row["example_id"], row["candidate_id"])].append(
            row
        )
    repeat_pairs: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    repeat_labels: dict[str, list[bool]] = defaultdict(list)
    for (judge, _, _), records in sorted(repeats_by_candidate.items()):
        for first, second in itertools.combinations(
            sorted(records, key=lambda row: row["repeat"]), 2
        ):
            for metric in ("unsupported_claim_rate", "completeness"):
                if first[metric] is not None and second[metric] is not None:
                    repeat_pairs[(judge, metric)].append((first[metric], second[metric]))
            for field in ("_claim_labels", "_fact_labels"):
                if first[field].keys() != second[field].keys():
                    raise ValueError("Repeat scoring requires identical claim/fact IDs")
                repeat_labels[judge].extend(
                    first[field][key] == second[field][key] for key in sorted(first[field])
                )
    repeat_correlations = [
        {
            "judge_model": judge,
            "metric": metric,
            "paired_rating_count": len(pairs),
            "spearman": _spearman([a for a, _ in pairs], [b for _, b in pairs]),
        }
        for (judge, metric), pairs in sorted(repeat_pairs.items())
    ]

    # Average repeats within each conversation before comparing condition rankings.
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (row["judge_model"], row["model_under_test"], row["condition"], row["example_id"])
        ].append(row)
    ratings: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for (judge, model, condition, example_id), records in grouped.items():
        ratings[(judge, model, condition)][example_id] = {
            "dataset": records[0].get("dataset", "unknown"),
            **{
                metric: _mean(row[metric] for row in records)
                for metric in ("unsupported_claim_rate", "completeness")
            },
        }
    method_rankings = []
    for first, second in itertools.combinations(judges, 2):
        models = sorted(
            {model for judge, model, _ in ratings if judge == first}
            & {model for judge, model, _ in ratings if judge == second}
        )
        for model in models:
            conditions = sorted(
                {condition for judge, m, condition in ratings if judge == first and m == model}
                & {condition for judge, m, condition in ratings if judge == second and m == model}
            )
            if len(conditions) < 2:
                continue
            shared_ids = set.intersection(
                *(
                    set(ratings[(judge, model, condition)])
                    for judge in (first, second)
                    for condition in conditions
                )
            )
            for metric, direction in (
                ("unsupported_claim_rate", "ascending"),
                ("completeness", "descending"),
            ):
                valid_ids = sorted(
                    example_id
                    for example_id in shared_ids
                    if all(
                        ratings[(judge, model, condition)][example_id][metric] is not None
                        for judge in (first, second)
                        for condition in conditions
                    )
                )
                scores = {first: [], second: []}
                for judge in (first, second):
                    for condition in conditions:
                        datasets: dict[str, list[float]] = defaultdict(list)
                        for example_id in valid_ids:
                            rating = ratings[(judge, model, condition)][example_id]
                            datasets[rating["dataset"]].append(rating[metric])
                        scores[judge].append(
                            _mean(statistics.mean(values) for values in datasets.values())
                        )
                correlation = _spearman(scores[first], scores[second]) if valid_ids else None
                method_rankings.append(
                    {
                        "judge_a": first,
                        "judge_b": second,
                        "model_under_test": model,
                        "metric": metric,
                        "preferred_direction": direction,
                        "conditions": conditions,
                        "paired_conversation_count": len(valid_ids),
                        "scores_judge_a": scores[first],
                        "scores_judge_b": scores[second],
                        "weighting": "equal dataset means after averaging repeats per conversation",
                        "spearman_rank_correlation": correlation,
                    }
                )
    all_repeat_labels = [value for values in repeat_labels.values() for value in values]
    return {
        "judge_models": judges,
        "pairwise": pairwise,
        "method_rankings": method_rankings,
        "repeat_consistency": {
            "score_correlations_by_judge_and_metric": repeat_correlations,
            "paired_repeat_label_agreement": statistics.mean(all_repeat_labels)
            if all_repeat_labels
            else None,
            "label_agreement_by_judge": {
                judge: statistics.mean(values) if values else None
                for judge, values in sorted(repeat_labels.items())
            },
            "repeated_candidate_count": sum(
                len(value) >= 2 for value in repeats_by_candidate.values()
            ),
        },
    }


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None

    def ranks(values: list[float]) -> list[float]:
        ordered = sorted(enumerate(values), key=lambda pair: pair[1])
        output = [0.0] * len(values)
        index = 0
        while index < len(ordered):
            end = index + 1
            while end < len(ordered) and ordered[end][1] == ordered[index][1]:
                end += 1
            rank = (index + 1 + end) / 2
            for position in range(index, end):
                output[ordered[position][0]] = rank
            index = end
        return output

    left_ranks, right_ranks = ranks(left), ranks(right)
    mean_left, mean_right = statistics.mean(left_ranks), statistics.mean(right_ranks)
    numerator = sum(
        (a - mean_left) * (b - mean_right) for a, b in zip(left_ranks, right_ranks, strict=True)
    )
    denominator = math.sqrt(
        sum((a - mean_left) ** 2 for a in left_ranks)
        * sum((b - mean_right) ** 2 for b in right_ranks)
    )
    return numerator / denominator if denominator else None
