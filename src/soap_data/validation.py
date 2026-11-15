from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from . import SCHEMA_VERSION
from .io import stable_hash


def _check_record(record: dict[str, Any], errors: list[str]) -> None:
    example_id = record.get("example_id", "<missing-id>")
    required_top_level = {
        "schema_version",
        "example_id",
        "source",
        "study",
        "conversation",
        "reference_note",
        "provenance",
    }
    missing = sorted(required_top_level - record.keys())
    if missing:
        errors.append(f"{example_id}: missing top-level fields {missing}")
        return
    if record["schema_version"] != SCHEMA_VERSION:
        errors.append(f"{example_id}: unsupported schema version {record['schema_version']!r}")
    for section in ("source", "study", "conversation", "reference_note", "provenance"):
        if not isinstance(record[section], dict):
            errors.append(f"{example_id}: {section} must be an object")
            return

    source = record["source"]
    for field in ("dataset", "source_record_id", "source_split", "source_file", "source_checksum"):
        if not isinstance(source.get(field), str) or not source[field].strip():
            errors.append(f"{example_id}: missing or invalid source.{field}")
    checksums = source.get("source_checksum", "").split(";")
    if not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in checksums):
        errors.append(f"{example_id}: source checksums must be SHA-256 hex digests")

    study = record["study"]
    if study.get("partition") not in {"evaluation", "development"}:
        errors.append(f"{example_id}: invalid study.partition {study.get('partition')!r}")
    if not isinstance(study.get("reporting_groups"), list) or not all(
        isinstance(v, str) and v for v in study["reporting_groups"]
    ):
        errors.append(f"{example_id}: study.reporting_groups must be a list of non-empty strings")
    if not isinstance(study.get("external_api_allowed"), bool):
        errors.append(f"{example_id}: study.external_api_allowed must be boolean")
    if not isinstance(study.get("judge_subset"), bool):
        errors.append(f"{example_id}: study.judge_subset must be boolean")

    conversation = record["conversation"]
    raw_text = conversation.get("raw_text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        errors.append(f"{example_id}: missing conversation.raw_text")
    turns = conversation.get("turns")
    if not isinstance(turns, list):
        errors.append(f"{example_id}: conversation.turns must be a list")
    else:
        if not turns:
            errors.append(f"{example_id}: no conversation turns were parsed")
        for index, turn in enumerate(turns, 1):
            if not isinstance(turn, dict):
                errors.append(f"{example_id}: conversation turn {index} must be an object")
                continue
            if not isinstance(turn.get("text"), str) or not turn["text"].strip():
                errors.append(f"{example_id}: conversation turn {index} has no text")
            if (
                not isinstance(turn.get("original_speaker"), str)
                or not turn["original_speaker"].strip()
            ):
                errors.append(f"{example_id}: conversation turn {index} has no original speaker")
            if turn.get("normalized_role") not in {"clinician", "patient", "other", "unknown"}:
                errors.append(
                    f"{example_id}: conversation turn {index} has an invalid normalized role"
                )
            if type(turn.get("turn_id")) is not int or turn["turn_id"] != index:
                errors.append(f"{example_id}: conversation turn IDs must be sequential from 1")
            start, end = turn.get("start"), turn.get("end")
            if (start is None) != (end is None):
                errors.append(
                    f"{example_id}: conversation turn {index} must have both or neither timestamps"
                )
            elif start is not None and (
                not isinstance(start, (int, float))
                or not isinstance(end, (int, float))
                or not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or end < start
            ):
                errors.append(f"{example_id}: conversation turn {index} has invalid timestamps")

    reference = record["reference_note"]
    if not isinstance(reference.get("raw_text"), str) or not reference["raw_text"].strip():
        errors.append(f"{example_id}: missing reference_note.raw_text")
    if reference.get("parse_status") not in {"parsed", "unparsed"}:
        errors.append(f"{example_id}: invalid reference_note.parse_status")
    if reference.get("parse_status") == "parsed" and not isinstance(
        reference.get("parsed_sections"), dict
    ):
        errors.append(f"{example_id}: parsed SOAP note must contain parsed_sections")
    if reference.get("parse_status") == "unparsed" and reference.get("parsed_sections") is not None:
        errors.append(f"{example_id}: unparsed SOAP note must not contain parsed_sections")

    provenance = record["provenance"]
    if not isinstance(provenance.get("content_hash"), str) or not re.fullmatch(
        r"[0-9a-f]{64}", provenance["content_hash"]
    ):
        errors.append(f"{example_id}: provenance.content_hash must be a SHA-256 hex digest")
    elif isinstance(raw_text, str) and isinstance(reference.get("raw_text"), str):
        expected_hash = stable_hash(
            {"conversation": raw_text, "reference_note": reference["raw_text"]}
        )
        if provenance["content_hash"] != expected_hash:
            errors.append(
                f"{example_id}: provenance.content_hash does not match normalized content"
            )
    if not isinstance(provenance.get("warnings"), list) or not all(
        isinstance(warning, str) for warning in provenance["warnings"]
    ):
        errors.append(f"{example_id}: provenance.warnings must be a list of strings")


def validate_cohort(
    evaluation: list[dict[str, Any]],
    development: list[dict[str, Any]],
    config: dict[str, Any],
    judge_ids: list[str],
) -> dict[str, Any]:
    errors: list[str] = []
    all_records = evaluation + development
    for record in all_records:
        _check_record(record, errors)

    ids = [record.get("example_id") for record in all_records]
    duplicates = sorted(value for value, count in Counter(ids).items() if count > 1)
    if duplicates:
        errors.append(f"Duplicate example IDs: {duplicates[:10]}")
    evaluation_ids = {record.get("example_id") for record in evaluation}
    development_ids = {record.get("example_id") for record in development}
    if evaluation_ids & development_ids:
        errors.append("Development and evaluation IDs overlap")

    eval_counts = Counter(record.get("source", {}).get("dataset") for record in evaluation)
    dev_counts = Counter(record.get("source", {}).get("dataset") for record in development)
    counts = config["counts"]
    expected_aci = counts["aci_bench"]
    policy = config["split_policy"]
    aci_eval_records = [
        record for record in evaluation if record.get("source", {}).get("dataset") == "aci_bench"
    ]
    split_counts = Counter(record["source"]["source_split"] for record in aci_eval_records)
    expected_eval_by_dataset = {
        "aci_bench": sum(expected_aci.values()),
        "primock57": counts["primock57"]["evaluation"],
        "omi_health": counts["omi_health"]["test_evaluation"],
    }
    expected_dev_by_dataset = {"omi_health": counts["omi_health"]["validation_development"]}
    checks = {
        "evaluation_total": len(evaluation) == counts["evaluation_total"],
        "development_total": len(development) == counts["development_total"],
        "evaluation_dataset_counts": dict(eval_counts) == expected_eval_by_dataset,
        "development_dataset_counts": dict(dev_counts) == expected_dev_by_dataset,
        "evaluation_partition_labels": all(
            record.get("study", {}).get("partition") == "evaluation" for record in evaluation
        ),
        "development_partition_labels": all(
            record.get("study", {}).get("partition") == "development" for record in development
        ),
        "aci_original_split_counts": dict(split_counts) == expected_aci,
        "aci_evaluation_split_policy": set(split_counts)
        == set(policy["aci_bench_evaluation_splits"]),
        "omi_evaluation_is_test": all(
            record["source"]["source_split"] == "test"
            for record in evaluation
            if record.get("source", {}).get("dataset") == "omi_health"
        ),
        "development_source_split_policy": all(
            record["source"]["dataset"] in policy["development_sources"]
            and record["source"]["source_split"]
            in policy["development_sources"][record["source"]["dataset"]]
            for record in development
        ),
        "judge_subset_total": len(judge_ids) == sum(config["judge_subset"].values()),
        "judge_subset_unique": len(judge_ids) == len(set(judge_ids)),
        "judge_ids_are_evaluation": set(judge_ids) <= evaluation_ids,
        "external_api_policy": all(
            record.get("study", {}).get("external_api_allowed")
            == config.get("external_api_allowed", False)
            for record in all_records
        ),
        "judge_subset_labels": all(
            record.get("study", {}).get("judge_subset")
            == (record.get("example_id") in set(judge_ids))
            for record in all_records
        ),
    }
    for name, passed in checks.items():
        if not passed:
            errors.append(f"Cohort check failed: {name}")

    official_test_splits = set(policy["aci_bench_official_test_splits"])
    invalid_test_labels = [
        record.get("example_id")
        for record in aci_eval_records
        if (record["source"]["source_split"] in official_test_splits)
        != ("aci_bench_official_test" in record["study"]["reporting_groups"])
    ]
    if invalid_test_labels:
        errors.append(
            "ACI official-test reporting labels disagree with source splits: "
            f"{invalid_test_labels[:10]}"
        )

    judge_records = [record for record in evaluation if record.get("example_id") in set(judge_ids)]
    judge_counts = Counter(record.get("source", {}).get("dataset") for record in judge_records)
    if dict(judge_counts) != config["judge_subset"]:
        errors.append(
            f"Judge subset composition differs from config: observed={dict(judge_counts)}"
        )
    invalid_aci_judges = [
        record["example_id"]
        for record in judge_records
        if record.get("source", {}).get("dataset") == "aci_bench"
        and record["source"].get("source_split") not in official_test_splits
    ]
    if invalid_aci_judges:
        errors.append(
            f"ACI judge subset contains non-official-test records: {invalid_aci_judges[:10]}"
        )

    transcript_hashes = Counter(
        stable_hash(record["conversation"]["raw_text"])
        for record in all_records
        if isinstance(record.get("conversation"), dict)
        and isinstance(record["conversation"].get("raw_text"), str)
    )
    duplicate_transcripts = [digest for digest, count in transcript_hashes.items() if count > 1]
    if duplicate_transcripts:
        errors.append(
            f"Exact duplicate normalized conversations found: {len(duplicate_transcripts)}"
        )

    turn_counts = Counter(
        record.get("source", {}).get("dataset")
        for record in all_records
        if isinstance(record.get("conversation"), dict) and record["conversation"].get("turns")
    )
    note_parse_counts = {
        dataset: dict(
            Counter(
                record.get("reference_note", {}).get("parse_status")
                for record in all_records
                if record.get("source", {}).get("dataset") == dataset
            )
        )
        for dataset in sorted({record.get("source", {}).get("dataset") for record in all_records})
    }
    warning_count = sum(
        len(record.get("provenance", {}).get("warnings", []))
        for record in all_records
        if isinstance(record.get("provenance"), dict)
    )
    return {
        "valid": not errors,
        "errors": errors,
        "counts": {
            "evaluation": len(evaluation),
            "development": len(development),
            "evaluation_by_dataset": dict(eval_counts),
            "development_by_dataset": dict(dev_counts),
            "aci_by_original_split": dict(split_counts),
            "judge_subset": len(judge_ids),
            "judge_subset_by_dataset": dict(judge_counts),
            "records_with_parsed_turns_by_dataset": dict(turn_counts),
            "reference_note_parse_status_by_dataset": note_parse_counts,
        },
        "checks": checks,
        "warning_count": warning_count,
        "exact_duplicate_conversations": len(duplicate_transcripts),
    }
