# SOAP Project ECS 282

Reproducible data integration, local generation, RQ1 experiments, and evaluation for the proposal's ACI-Bench, PriMock57, and OMI Health cohorts.

## Data policy and layout

Raw sources and generated records live under `data/` and are excluded from Git. The source snapshots are checksum-tracked in the generated build manifest. Do not commit transcripts, notes, or generated clinical text. Original wording, speaker labels, doses, negation, and uncertainty markers are preserved; only Unicode and whitespace are normalized. SOAP section parsing is best-effort and never replaces the full reference note.

The fixed v1 cohort follows the proposal: all 207 ACI-Bench records (including its train and validation source splits, reserved for this study's evaluation), all 57 PriMock57 consultations, a seeded sample of 100 OMI Health test records, and a separate seeded sample of 40 OMI Health validation records for development. ACI's original split is preserved on every record; its 120 official test records are reported separately. The shared judge subset contains 20 ACI official-test records, 10 PriMock57 records, and 20 OMI records. Its IDs are written before model generation. The ACI train/validation records are not development or tuning data for this project.

`external_api_allowed` is false until dataset terms are reviewed and explicitly recorded. Acquisition and preprocessing do not submit clinical text to model services. Generation uses local vLLM; hosted auxiliary/judge calls require explicit permission in both configuration and metadata.

## Acquire and build

From this directory, use Python 3.10 or later. Parquet reading requires the `pyarrow` dependency declared in `pyproject.toml`.

```bash
python -m pip install -e .
soap-data acquire --project-root .
soap-data build --project-root .
```

Alternatively, run from the source tree without installing the package:

```bash
PYTHONPATH=src python -m soap_data.cli acquire --project-root .
PYTHONPATH=src python -m soap_data.cli build --project-root .
```

Acquisition retrieves ACI-Bench from the Hugging Face Parquet mirror, PriMock57's official GitHub archive (the audio is not needed), and OMI Health test/validation JSON files. Each source is pinned to an immutable commit in `src/soap_data/source_pins.py`; acquisition fails instead of following a moving branch. The ACI mirror is a distribution copy of the original benchmark, not a different cohort. `data/raw/acquisition_manifest.json` records pinned revisions, source URLs, and downloaded-file SHA-256 values. `data/processed/v1/build_manifest.json` records source-file checksums, dataset versions, and SHA-256 values for every generated artifact except the build manifest itself (which cannot checksum itself).

| Dataset | Pinned revision |
|---|---|
| ACI-Bench Hugging Face mirror | `211dde0fcc7b4e7770b92c56f782452af09fd580` |
| PriMock57 GitHub repository | `cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5` |
| OMI Health Hugging Face dataset | `9d5d62558de21193e9ba4a7500f42edfe94027c3` |

## Outputs

- `catalog.jsonl`: canonical records, including references.
- `evaluation_inputs.jsonl`: evaluation conversations only, with no reference-note field.
- `evaluation_targets.jsonl`: reference notes joined by `example_id`.
- `development.jsonl`: the 40 OMI validation examples.
- `metadata.jsonl`: provenance and study group fields.
- `judge_subset_ids.json`, `aci_official_test_ids.json`, `omi_selection.json`: frozen selections.
- `audit_report.json` and `audit_report.md`: counts and validation results.
- `build_manifest.json`: config, source, and generated-artifact checksums. It self-excludes from its artifact checksum inventory.

## Checks

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python -m pip install -e ".[dev]"
ruff format --check src tests
ruff check src tests
```

The full cohort build fails closed unless the expected source split and cohort counts, record schema, non-empty input/reference text, turn structure, unique IDs, disjoint development/evaluation IDs, judge-subset composition, and input/target alignment all validate. The build re-reads serialized input and target files and checks that evaluation inputs contain only the schema version, example ID, and conversation.

The [November 5 validation report](docs/validation_2026-11-05.md) records the complete code audit, original-source integration checks, live local smokes, feature inventory, and remaining limits. Original-data integration tests run when the ignored raw/processed datasets are present; ordinary unit tests do not download data. JSON artifacts are written atomically, and malformed or nonfinite measurements and truncated completions are rejected.

## Full inference preparation and progress

The [full-run runbook](docs/full_inference_runbook.md) covers the prepared RQ1 profile: **64 concurrent requests per endpoint**, temperature **0.8**, N=**2/4/8**, pinned model revisions, a 32K serving context, per-request latency/tokens, durable checkpoints, and exact request counts. The initial draft-only phase sends no hosted feedback/reranking calls. Preparation itself sends no model requests and does not restart servers.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  /home/faizanf/miniconda3/envs/monofacts/bin/python -m soap_data.cli prepare-inference \
  --project-root . --plan configs/rq1_full_run.json --output data/runs/rq1_v5_c64
```

This writes frozen settings, full prompts, token audits, hardware/software versions, readiness blockers, and future restart/run scripts under ignored `data/runs/rq1_v5_c64/`. The 64-concurrent-request draft phase is launched in a persistent background session. Current servers require the prepared restart settings; hosted auxiliary credentials, verified prices, and external-processing approval remain separate prerequisites for the completion phase.

## RQ1: inference-time compute

`rq1-run` implements the proposal's direct generation, one-round feedback and revision, and best-of-N sampling with reranking. Every condition uses the same first draft for a conversation. The lower-N pools are prefixes of the higher-N pools, so comparisons reuse the same first draft and earlier candidate samples. The runner saves each selected note, candidate pool, token usage, per-note latency, GPU utilization measurements, auxiliary API charges, prompt/version hashes, and a run manifest. Protocol-v5 latency uses independent request durations: refinement sums dependent request times and best-of-N uses the maximum candidate duration plus reranking; local queue waits are recorded separately. GPU seconds are an active-GPU utilization integral apportioned across concurrent requests by token count; the manifest describes this estimate. Use an otherwise idle study GPU and keep its index, request concurrency, sampling settings, and GPU-hour rate fixed between development and evaluation.

GPU seconds and latency are development estimates: sampled utilization is not request-level CUDA profiling, and reconstructed method latency uses per-request observations from a shared maximum-N workload. Independent policy timing and controlled serving/version settings are still needed for final efficiency claims. These limitations are included in the manifest. RQ1 protocol **5** retains fixed generated-note budgets and generator temperature **0.8**, and adds 64-way per-request telemetry, durable resume, and a separate draft phase. The protocol and prompt hashes are saved in manifests; budget snapshots from earlier protocols are rejected.

The proposal uses Gemma 4 E4B IT and Qwen3-4B for the full method comparison. Gemma 4 E2B IT and Qwen3-8B are direct-only paper baselines. E2B can still run development-only pipeline smokes, but the runner rejects its non-direct evaluation conditions. For a paper calibration/evaluation, refinement feedback and best-of-N reranking must use hosted GPT-6 Luna, with its current API token prices supplied to the runner. The repository currently sets `external_api_allowed: false`; review source terms, record the approval in the cohort config, rebuild metadata so each selected record carries that approval, and set the API key before running hosted calls. The runner fails before sending data while either permission record is false. Under the user-approved protocol amendment, the three budgets are fixed at **N=2, 4, and 8 candidate notes**, including the shared first draft. They are multiples of the direct note count, not GPU-token or dollar-cost multiples. No budget is moved to refinement cost and no cost calibration is required to choose N. All four local note generators default to temperature **0.8**, and RQ1 evaluation enforces it. The 40 OMI development conversations remain available for workflow and prompt validation. See the [protocol and inference counts](docs/rq1_protocol_v4.md).

In the command template below, the zero API rates are placeholders and intentionally fail validation. Replace both with the verified provider prices in USD per million tokens before running; the external-permission gate also remains closed until the terms review is complete.

```bash
# Run on the full-method model actually served at the local vLLM endpoint.
soap-data rq1-run \
  --project-root . \
  --partition development \
  --model google/gemma-4-E4B-it \
  --base-url http://127.0.0.1:8002/v1 \
  --gpu-index 2 \
  --auxiliary-base-url https://provider.example/v1 \
  --auxiliary-model gpt-6-luna \
  --allow-external \
  --aux-input-usd-per-million 0 \
  --aux-output-usd-per-million 0 \
  --methods direct refinement best_of_n \
  --n-values 2 4 8 \
  --temperature 0.8 \
  --output data/generated/gemma4_e4b_rq1_development.jsonl

# Optional: record a validated development configuration; N is already fixed.
soap-data rq1-freeze-budgets \
  --pilot data/generated/gemma4_e4b_rq1_development.jsonl \
  --output data/evaluations/gemma4_e4b_rq1_budgets.json

# Run the unchanged configuration and all 364 frozen evaluation conversations.
soap-data rq1-run \
  --project-root . \
  --partition evaluation \
  --model google/gemma-4-E4B-it \
  --base-url http://127.0.0.1:8002/v1 \
  --gpu-index 2 \
  --auxiliary-base-url https://provider.example/v1 \
  --auxiliary-model gpt-6-luna \
  --allow-external \
  --aux-input-usd-per-million 0 \
  --aux-output-usd-per-million 0 \
  --methods direct refinement best_of_n \
  --n-values 2 4 8 \
  --temperature 0.8 \
  --output data/generated/gemma4_e4b_rq1_evaluation.jsonl
```

For a workflow smoke with the currently available E2B service, use `--partition development --limit 1 --methods direct refinement best_of_n --n-values 2`; that partial run cannot freeze budgets or support a paper conclusion. On evaluation, full-method runs require all three methods, exactly N=2/4/8, temperature 0.8, and all 364 evaluation inputs. Direct-only proposal models are limited to direct generation in evaluation. A budget file is optional. The snapshot command validates a complete development run and records the fixed N values regardless of observed dollar costs. If supplied, the runner also checks that the model, prompts, sampling, concurrency, GPU, and rates match the saved configuration. Development smokes may use a subset of N=2/4/8. Reports retain measured-cost comparisons and also emit note-count scaling comparisons, which do not require GPU-cost measurements.

```bash
soap-data evaluate \
  --project-root . \
  --generated data/generated/gemma4_e4b_rq1_evaluation.jsonl \
  --judgment-scores data/evaluations/gemma4_e4b_rq1_judgment_scores.json.examples.jsonl \
  --output data/evaluations/gemma4_e4b_rq1_metrics.json
```

Evaluation reports reference ROUGE-1/2/L, optional BERTScore and biomedical entity overlap, separate lexical dose and negation-marker diagnostics, and paired conversation-bootstrap intervals by dataset and equal-weight dataset macro. Judge-scored unsupported-claim rate and completeness feed measured-cost quality points, a closest-actual-cost comparison of refinement versus best-of-N, and adjacent marginal-gain signals. Cost points include the configured GPU-hour price and sensitivity columns at $0.50 and $2/hour. A `no_detected_incremental_gain` signal is explicitly not an equivalence test or proof of a plateau. Judge-score comparisons require complete coverage of the fixed 50-conversation judge subset; the 364-note reference metrics are reported separately.

## Local model generation

The generation command targets a loopback OpenAI-compatible vLLM endpoint, discovers the served model when `--model` is omitted, defaults to 64 concurrent requests, and supports an explicit limit up to 64. It records durable per-request usage/timing journals; `--resume` reuses validated completed requests. It joins the target-free `metadata.jsonl` by `example_id` to choose a prompt for the dataset and, for ACI-Bench, its subtype. OMI Health uses its abbreviated `S/O/A/P` headings; PriMock57 uses its consultation-note abbreviations; ACI-Bench uses subtype-aware clinical-note headings. Generator temperature defaults to 0.8 for Gemma and Qwen, with optional reasoning disabled. Generated notes and a run manifest are written under ignored `data/generated/`.

Prompt version `example-style-v6` includes a fixed fictional example note for each format instead of naming the dataset in the model's prompt. Examples live with the templates in `src/soap_data/generation.py`, demonstrate formatting only, and instruct the model to use clinical facts from the current conversation. Their structures were checked against five original notes each for OMI and PriMock, and five per ACI subtype; see the [structure review](docs/prompt_structure_review_2026-11-05.md). OMI uses inline `S:/O:/A:/P:` paragraphs, PriMock uses flexible shorthand/history, and ACI uses uppercase main headings with subtype-specific assessment/plan organization. No evaluation reference notes are inserted as examples. Direct generation, RQ1 candidate generation, and revision share these templates. Existing optional RQ1 configuration snapshots must be regenerated when their prompt hashes or protocol settings change; N remains fixed at 2/4/8.

```bash
soap-data generate --project-root . --concurrency 64 --limit 64
```

Use `--input`, `--metadata`, `--output`, `--base-url`, and `--model` to select another local run. `--limit` supports a small smoke test; omit it to generate notes for all evaluation inputs. Each output row is keyed by `example_id` and contains the selected dataset prompt ID, model output, request parameters, latency, usage, and status. The run manifest stores input, metadata, and output hashes, prompt IDs and hashes, requested and observed concurrency, model ID, and prompt version. Non-loopback URLs are rejected to keep clinical conversations from being sent to hosted endpoints accidentally.

## Evaluation

Reference evaluation joins generated notes to the frozen `evaluation_targets.jsonl` by `example_id` and validates the corresponding input hash. It computes ROUGE-1/2/L precision, recall, and F1 on every supplied note; reports dataset and source reporting-group scores, a dataset-equal macro-average, per-note latency, and paired conversation bootstrap intervals when conditions share IDs. The generated output remains target-free; references are read only in the evaluation step. Evaluation artifacts are ignored by Git.

```bash
soap-data evaluate \
  --project-root . \
  --generated data/generated/gemma4_e2b_it_c64_dataset_prompts_v4.jsonl
```

Use repeated `--generated` options to compare models or methods. Generated records may include `method`, `condition`, `decoding`, and measured `gpu_seconds`; otherwise method and condition default to `direct`. For externally recorded per-note GPU utilization, provide `--resource-metrics` JSONL rows keyed by `example_id`, `model`, and `condition`, with a non-negative `gpu_seconds`. Cost is left null when GPU-seconds are unavailable rather than treating response latency as GPU time. Auxiliary API charges are computed only from `auxiliary_api_usage` or `auxiliary_api_cost_usd`, never from local generator token usage. The default GPU rate is $1/hour, with `--gpu-hour-usd` for sensitivity analyses. API token rates can be set with `--aux-api-input-usd-per-million` and `--aux-api-output-usd-per-million`.

BERTScore and biomedical NER are optional for pipeline smokes because their model weights and versions must be fixed before reporting results. Install `python -m pip install -e ".[evaluation]"` and choose the exact model explicitly with `--bertscore-model` and `--ner-model`. Use `--require-proposal-metrics` for a final report; it fails unless both metrics are configured and complete. NER matches case-insensitive entity strings and records the configured spaCy model. All runs also report separate exact lexical dose/unit and negation-marker overlap diagnostics; these do not establish medication correctness or negation scope. Keep the package and model revisions fixed across all conditions.

Pass the per-candidate JSONL emitted by `score-judgments` with `--judgment-scores` to attach faithfulness and completeness to measured costs. The report then contains cost-quality points by judge, model, method, and condition; points with missing GPU-seconds have null cost and are not treated as observed-cost results.

The frozen judge subset is `data/processed/v1/judge_subset_ids.json` (20 ACI official-test, 10 PriMock57, and 20 OMI Health conversations). The `judge` command prepares one shared fact list per conversation, extracts claims separately for each candidate note, and applies a shared structured rubric. Local loopback judging supports end-to-end development checks; its scores are not substitutes for the proposal's three target judges. It can also call a hosted OpenAI-compatible endpoint only when `--allow-external` is explicit, the cohort config and every selected metadata record set `external_api_allowed: true`, and an API key is supplied through the selected environment variable. Hosted endpoints must use HTTPS. The current cohort configuration has `external_api_allowed: false`, so hosted requests stop before any clinical text is sent.

```bash
# Prepare shared evidence once, for every model/method candidate to be judged.
soap-data judge \
  --project-root . \
  --generated data/generated/gemma4_e2b_it_c64_dataset_prompts_v4.jsonl \
  --extractor-model google/gemma-4-E2B-it \
  --prepare-only \
  --output data/evaluations/prepared.jsonl

# Reuse that evidence for the local development judge.
soap-data judge \
  --project-root . \
  --generated data/generated/gemma4_e2b_it_c64_dataset_prompts_v4.jsonl \
  --evidence data/evaluations/prepared.jsonl.evidence.json \
  --model google/gemma-4-E2B-it \
  --output data/evaluations/gemma4_local_judgments.jsonl

soap-data score-judgments \
  --judgments data/evaluations/gemma4_local_judgments.jsonl \
  --output data/evaluations/gemma4_local_judgment_scores.json

soap-data evaluate \
  --project-root . \
  --generated data/generated/gemma4_e2b_it_c64_dataset_prompts_v4.jsonl \
  --judgment-scores data/evaluations/gemma4_local_judgment_scores.json.examples.jsonl \
  --output data/evaluations/gemma4_reference_metrics.json
```

`judge` emits aligned claim and fact labels, token usage, and versioned extractor/rubric metadata. Re-run it once per judge model using the same prepared evidence; pass every RQ1 generated file to the preparation step so every comparison candidate receives the same extracted conversation facts. Hosted judging requires this pre-prepared evidence, preventing each judge model from building a different evidence set. After dataset/API terms are reviewed and permissions are recorded, hosted usage follows this pattern:

```bash
soap-data judge \
  --project-root . \
  --generated data/generated/gemma4_e4b_rq1_evaluation.jsonl \
  --evidence data/evaluations/gemma4_e4b_rq1_prepared.jsonl.evidence.json \
  --base-url https://provider.example/v1 \
  --model provider-judge-model \
  --allow-external \
  --api-key-env PROVIDER_API_KEY \
  --api-input-usd-per-million 0 \
  --api-output-usd-per-million 0 \
  --output data/evaluations/provider_rq1_judgments.jsonl
```

The zero judge-rate values are placeholders that fail validation; replace them with verified provider prices. Hosted judge outputs store per-call token use and cost; if evidence extraction is hosted, its separate token use and cost are stored in the shared evidence JSON. The proposal excludes judge spending from inference-method cost curves.

`score-judgments` computes unsupported-claim rate (contradicted and absent over assessable claims), completeness (fully included over assessable conversation facts), unclear rates, repeat consistency, and pairwise judge agreement when multiple judges have scored the same candidates. Use `score-judgments --require-full-subset` for final judge scores to fail unless every candidate/repeat covers all 50 frozen conversations. The active judges are DeepSeek V4.1 Flash 1017 (replacing the proposal's V4 Pro by user instruction), GPT-6 Luna, and Llama 3.3 70B; configure their actual compatible endpoints and exact model IDs after permission review.
Full-subset scoring checks the actual frozen IDs, not only a count of 50. Use `--project-root` or `--judge-subset` when scoring outside this directory. Judge results retain input/note/evidence hashes; stale or inconsistent scores are rejected and legacy scores without proof cannot qualify as verified final coverage. Reports generated before the November 5 statistical corrections should be regenerated.

Monitor the current background draft run from any directory:

```bash
watch -n 5 bash /data2/faizanf/282-project/soap-project-ecs282/scripts/monitor_inference.sh
```

The display shows per-model completion counts, active requests, errors, throughput, and an ETA in Pacific time after initial completions. The run persists after disconnecting.

Current inference records use a 4,096-token output cap and 32,768-token context at concurrency 64. Canonical model outputs and request logs are under `data/runs/rq1_v5_c64/`. Qwen3-8B measurement details are in `qwen_8b/measurements.json`.

OpenRouter judge profiles are available as `judge --profile llama` and
`judge --profile deepseek`. They load `OPENROUTER_API_KEY` from the root `.env`, use
restricted provider routes, and disable reasoning. See [OpenRouter setup, verification, and
cost comparison](docs/openrouter_judges.md).

The standard-decoding evaluator run uses the same 600 notes and shared evidence
for DeepSeek Flash and Llama, plus 60 repeat judgments per judge. Monitor its
persistent tmux session with:

```bash
watch -n 5 bash scripts/monitor_judges.sh
```

See [judge run details and checkpoint resume](docs/standard_judge_run.md).
