"""Offline integration checks against locally acquired, ignored original datasets."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path

from soap_data.build import build
from soap_data.io import read_json, read_jsonl, sha256_file
from soap_data.normalize import text
from soap_data.source_pins import PRIMOCK57_REVISION, SOURCE_REVISIONS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed/v1"


@unittest.skipUnless(
    (RAW / "acquisition_manifest.json").is_file() and (PROCESSED / "catalog.jsonl").is_file(),
    "Original datasets are not acquired locally",
)
class OriginalDatasetIntegrationTests(unittest.TestCase):
    def test_pinned_sources_and_extracted_primock_files_match_manifest(self):
        manifest = read_json(RAW / "acquisition_manifest.json")
        self.assertEqual(manifest["source_revisions"], SOURCE_REVISIONS)
        for name, digest in manifest["sources"]["aci_bench_huggingface_mirror"].items():
            self.assertEqual(sha256_file(RAW / "aci_bench" / name), digest, name)
        for name, key in [("test.json", "omi_test"), ("validation.json", "omi_validation")]:
            for location in ("omi_health", "downloads"):
                self.assertEqual(sha256_file(RAW / location / name), manifest["sources"][key])
        archive = RAW / "downloads" / f"primock57-{PRIMOCK57_REVISION}.zip"
        self.assertEqual(sha256_file(archive), manifest["sources"]["primock57"])
        count = 0
        with zipfile.ZipFile(archive) as stream:
            for member in stream.infolist():
                if member.is_dir() or not (
                    member.filename.endswith(".TextGrid")
                    or "/notes/" in member.filename
                    and member.filename.endswith(".json")
                ):
                    continue
                files = list((RAW / "primock57").rglob(Path(member.filename).name))
                self.assertEqual(len(files), 1)
                self.assertEqual(files[0].read_bytes(), stream.read(member))
                count += 1
        self.assertEqual(count, 171)

    def test_all_404_canonical_records_preserve_original_content(self):
        import pyarrow.parquet as pq

        catalog = read_jsonl(PROCESSED / "catalog.jsonl")
        by_id = {row["example_id"]: row for row in catalog}
        checked = Counter()
        for path in (RAW / "aci_bench").rglob("*.parquet"):
            for row in pq.read_table(path).to_pylist():
                source_id = str(row.get("id", row.get("encounter_id")))
                canonical = by_id["aci_bench:" + source_id]
                self.assertEqual(canonical["conversation"]["raw_text"], text(row["dialogue"]))
                self.assertEqual(canonical["reference_note"]["raw_text"], text(row["note"]))
                checked["aci_bench"] += 1
        for split in ("test", "validation"):
            rows = [
                json.loads(line)
                for line in (RAW / "omi_health" / f"{split}.json").read_text().splitlines()
                if line.strip()
            ]
            for canonical in catalog:
                source = canonical["source"]
                if source["dataset"] != "omi_health" or source["source_split"] != split:
                    continue
                row = rows[source["dataset_metadata"]["source_row_index"]]
                self.assertEqual(canonical["conversation"]["raw_text"], text(row["dialogue"]))
                self.assertEqual(canonical["reference_note"]["raw_text"], text(row["soap"]))
                checked["omi_health"] += 1
        for canonical in catalog:
            source = canonical["source"]
            if source["dataset"] != "primock57":
                continue
            filename = source["source_file"].split(";")[-1].split("/")[-1]
            path = next((RAW / "primock57").rglob(filename))
            self.assertEqual(canonical["reference_note"]["raw_text"], text(read_json(path)["note"]))
            utterances = 0
            for speaker in ("doctor", "patient"):
                path = next(
                    (RAW / "primock57").rglob(
                        source["source_record_id"] + "_" + speaker + ".TextGrid"
                    )
                )
                utterances += sum(
                    bool(value.strip())
                    for value in re.findall(r'\btext\s*=\s*"((?:[^"]|"")*)"', path.read_text())
                )
            self.assertEqual(utterances, len(canonical["conversation"]["turns"]))
            checked["primock57"] += 1
        self.assertEqual(dict(checked), {"aci_bench": 207, "omi_health": 140, "primock57": 57})

    def test_complete_rebuild_matches_every_frozen_artifact(self):
        frozen = read_json(PROCESSED / "build_manifest.json")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "rebuilt"
            result = build(ROOT, output_root=output)
            self.assertTrue(result["valid"])
            self.assertEqual(result["counts"]["evaluation"], 364)
            self.assertEqual(result["counts"]["development"], 40)
            self.assertEqual(result["counts"]["judge_subset"], 50)
            for name, digest in frozen["output_sha256"].items():
                self.assertEqual(sha256_file(PROCESSED / name), digest, name)
                self.assertEqual(sha256_file(output / name), digest, name)
