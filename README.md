# SOAP Project ECS 282

Reproducible preprocessing for the proposal's ACI-Bench, PriMock57, and OMI Health cohorts.

## Data policy and layout

Raw sources and generated records live under `data/` and are excluded from Git. The source snapshots are checksum-tracked in the generated build manifest. Do not commit transcripts, notes, or generated clinical text. Original wording, speaker labels, doses, negation, and uncertainty markers are preserved; only Unicode and whitespace are normalized. SOAP section parsing is best-effort and never replaces the full reference note.

The fixed v1 cohort follows the proposal: all 207 ACI-Bench records (including its train and validation partitions, used here only as evaluation data), all 57 PriMock57 consultations, a seeded sample of 100 OMI Health test records, and a separate seeded sample of 40 OMI Health validation records for development. The shared judge subset contains 20 ACI official-test records, 10 PriMock57 records, and 20 OMI records. Its IDs are written before model generation.

`external_api_allowed` is false until dataset terms are reviewed and explicitly recorded. The pipeline does not send data to any service. In particular, verify source and derivative permissions before using hosted model APIs.

## Acquire and build

From this directory, Python 3.10 or later is sufficient; the pipeline uses only the standard library.

```bash
python -m soap_data.cli acquire --project-root .
python -m soap_data.cli build --project-root .
```

To run the package directly from the source tree before installation:

```bash
PYTHONPATH=src python -m soap_data.cli acquire --project-root .
PYTHONPATH=src python -m soap_data.cli build --project-root .
```

Acquisition retrieves ACI-Bench from the Figshare file cited by its official repository; if Figshare rejects the automated download, it falls back to the Hugging Face mirror that carries all 207 records across the five original splits. It also retrieves PriMock57's official GitHub archive (the audio is not needed) and pinned OMI Health test/validation JSON files from Hugging Face. The ACI mirror is a distribution copy of the original benchmark, not a different cohort. Source URLs, acquisition route, and raw file checksums are recorded in `data/raw/acquisition_manifest.json`; per-record source checksums are recorded in `data/processed/v1/build_manifest.json`.

## Outputs

- `catalog.jsonl`: canonical records, including references.
- `evaluation_inputs.jsonl`: evaluation conversations only, with no reference-note field.
- `evaluation_targets.jsonl`: reference notes joined by `example_id`.
- `development.jsonl`: the 40 OMI validation examples.
- `metadata.jsonl`: provenance and study group fields.
- `judge_subset_ids.json`, `aci_official_test_ids.json`, `omi_selection.json`: frozen selections.
- `audit_report.json` and `audit_report.md`: counts and validation results.
- `build_manifest.json`: config, source, and generated-artifact checksums.

## Checks

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The full cohort build fails closed unless the expected split counts, overall counts, unique IDs, references, disjoint development/evaluation IDs, and 50 judge-subset IDs all validate.
