from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from . import __version__
from .adapters import aci_bench, omi_health, primock57
from .cohort import apply_cohort_metadata, assign_judge_subset
from .io import read_json, sha256_file, stable_hash, write_json, write_jsonl
from .validation import validate_cohort


def build(project_root: Path, *, raw_root: Path | None = None, output_root: Path | None = None,
          config_path: Path | None = None) -> dict[str, Any]:
    project_root = project_root.resolve()
    raw_root = (raw_root or project_root / "data/raw").resolve()
    output_root = (output_root or project_root / "data/processed/v1").resolve()
    config_path = config_path or project_root / "configs/cohort_v1.json"
    config = read_json(config_path)
    aci_root, primock_root, omi_root = raw_root / "aci_bench", raw_root / "primock57", raw_root / "omi_health"
    aci_records = aci_bench.load(aci_root)
    primock_records = primock57.load(primock_root)
    omi_eval, omi_dev, omi_selection = omi_health.load(
        omi_root, seed=int(config["seed"]),
        test_sample_size=int(config["counts"]["omi_health"]["test_evaluation"]),
        validation_sample_size=int(config["counts"]["omi_health"]["validation_development"]),
    )
    evaluation = aci_records + primock_records + omi_eval
    development = omi_dev
    for record in aci_records + primock_records + omi_eval:
        record["study"]["partition"] = "evaluation"
    judge_ids = assign_judge_subset(evaluation, seed=int(config["seed"]), counts=config["judge_subset"])
    judge_set = set(judge_ids)
    apply_cohort_metadata(evaluation + development, external_api_allowed=config.get("external_api_allowed", False), judge_ids=judge_set)
    report = validate_cohort(evaluation, development, config, judge_ids)
    if not report["valid"]:
        raise ValueError("Cohort validation failed:\n- " + "\n- ".join(report["errors"]))

    evaluation.sort(key=lambda r: r["example_id"])
    development.sort(key=lambda r: r["example_id"])
    all_records = evaluation + development
    # Keep the generation artifact free of note-derived source metadata (e.g. PriMock highlights).
    inputs = [{"schema_version": r["schema_version"], "example_id": r["example_id"], "conversation": r["conversation"]} for r in evaluation]
    targets = [{"example_id": r["example_id"], "reference_note": r["reference_note"]} for r in evaluation]
    metadata = [{"example_id": r["example_id"], "source": r["source"], "study": r["study"], "provenance": r["provenance"]} for r in all_records]
    outputs = {
        "catalog.jsonl": all_records,
        "development.jsonl": development,
        "evaluation_inputs.jsonl": inputs,
        "evaluation_targets.jsonl": targets,
        "metadata.jsonl": metadata,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    for name, records in outputs.items():
        write_jsonl(output_root / name, records)
    write_json(output_root / "judge_subset_ids.json", {"cohort_version": config["cohort_version"], "seed": config["seed"], "example_ids": judge_ids})
    write_json(output_root / "aci_official_test_ids.json", {"example_ids": sorted(r["example_id"] for r in evaluation if "aci_bench_official_test" in r["study"]["reporting_groups"])})
    write_json(output_root / "omi_selection.json", omi_selection)
    write_json(output_root / "audit_report.json", report)
    rows = [f"| {name} | {value} |" for name, value in sorted(report["counts"].items()) if not isinstance(value, dict)]
    audit_markdown = "\n".join([
        f"# Cohort audit: {config['cohort_version']}", "", f"Valid: **{report['valid']}**", "",
        "| Measure | Count |", "|---|---:|", *rows, "",
        f"Warnings: {report['warning_count']}",
    ]) + "\n"
    (output_root / "audit_report.md").write_text(audit_markdown, encoding="utf-8")
    source_checksums = {}
    for record in all_records:
        source_checksums.setdefault(record["source"]["dataset"], set()).add(record["source"]["source_checksum"])
    manifest = {
        "pipeline_version": __version__, "schema_version": "1.0.0", "cohort_version": config["cohort_version"],
        "config_sha256": sha256_file(config_path),
        "source_checksums": {name: sorted(values) for name, values in sorted(source_checksums.items())},
        "counts": report["counts"],
        "output_sha256": {name: sha256_file(output_root / name) for name in outputs},
        "record_hash": stable_hash([r["provenance"]["content_hash"] for r in all_records]),
        "deterministic": True,
    }
    write_json(output_root / "build_manifest.json", manifest)
    return {"output_root": str(output_root), **report, "manifest": manifest}
