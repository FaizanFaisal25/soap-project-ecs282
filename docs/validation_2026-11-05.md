> Historical audit of the earlier cost-calibrated protocol. The current [RQ1 protocol v4](rq1_protocol_v4.md) supersedes its budget-selection descriptions with fixed N=2/4/8 note counts and temperature 0.8.

# Implementation validation — November 5, 2026

The preprocessing, generation, RQ1, judging, evaluation, and CLI paths were reviewed together. No skills or hosted model services were used. The tests and measurements below describe validation coverage; they do not constitute RQ1 findings.

## Validation evidence

- All **404 canonical records** were checked against the original local sources: **207 ACI-Bench, 57 PriMock57, and 140 OMI Health** (100 evaluation + 40 development). Original conversation/reference wording matched the documented whitespace/Unicode normalization. PriMock turn counts matched the nonempty original TextGrid intervals.
- The immutable acquisition revisions and all current source checksums matched. All **171 PriMock transcript/note files** matched the pinned downloaded archive. An unused older `primock57-main.zip` remains in downloads; the acquisition code and integration tests use the pinned archive explicitly.
- A complete build into a temporary directory reproduced every frozen processed artifact byte for byte. The study has **364 evaluation conversations, 40 development conversations, 120 ACI official-test IDs, and 50 frozen judge IDs** (20 ACI official-test, 10 PriMock, 20 OMI).
- **All 46 tests passed under Python 3.11.15 in the dedicated `soap` environment.** The suite includes original-data integration checks, actual local HTTP requests with **64 simultaneously active requests**, both proposal model-family profiles, shared candidate prefixes, usage accounting, failure cleanup, data permissions, stale judgments, and statistical direction/pairing checks.
- Live Gemma E2B generated **three new notes**, one per dataset, with no errors or token-limit truncation. A local extraction → judging → scoring → reference-evaluation smoke succeeded for one note. A one-conversation RQ1 development smoke produced **direct, refinement, best-of-2, and best-of-3** outputs with shared first drafts, nested pools, and GPU telemetry. The existing 64-note output also passed reference evaluation.
- Live judge scores retained matching note, input, and evidence hashes. Partial smoke artifacts were marked incomplete and produced no plateau conclusions.
- Python compilation, Ruff lint, Ruff formatting, Git whitespace validation, and Bash syntax checks of the Gemma/Qwen launchers passed.

The detailed offline checks are in `tests/test_original_data.py` and `tests/test_validation_audit.py`. Local smoke artifacts and a nonclinical machine-readable summary are under ignored `data/evaluations/validation_2026-11-05/`.

## Corrections made during the audit

1. Fixed the sign of adjacent cost-quality differences. Improvements now mean lower unsupported-claim rate and higher completeness when moving from the previous to the current condition.
2. Made bootstrap sampling deterministic across input order/process hash ordering.
3. Fixed judge method rankings to compare conditions within each generator on shared conversations, averaging repeats per conversation and weighting datasets equally. Previously each condition was isolated and yielded no meaningful method ranking.
4. Separated repeat-score correlations by judge and metric, used all repeat pairs, and aligned labels by ID. Constant-score Spearman and degenerate Cohen kappa are reported as undefined (`null`).
5. Bound scores to generated-note/input hashes and shared evidence. Duplicate scored repeats, mismatched model/method/condition metadata, stale notes, and inconsistent evidence are rejected. Legacy scores without content hashes are identified and cannot qualify as verified final judge coverage.
6. Checked exact membership of the frozen judge subset, rather than accepting any 50 IDs. Failed full-subset scoring does not leave a new scored sidecar.
7. Prevented partial GPU measurements from appearing as total method cost and preserved the distinction between local auxiliary tokens and billed API tokens. Full-cohort coverage now applies to every model/condition, rather than the union of partial conditions.
8. Rejected truncated/filtered completions, nonfinite/negative measurements, malformed token usage, duplicate generation metadata, non-object JSONL, and non-boolean API permission configuration. JSON/JSONL writes are atomic and preserve the previous file if serialization fails.
9. Ensured the GPU sampler stops when an inference stage raises. Added feedback/reranker prompt hashes to the frozen calibration contract and advanced the RQ1 protocol to **version 3**.
10. Fixed ACI split inference so filenames take precedence over unrelated ancestor directories; preserved ambiguous numeric speaker IDs as unknown; corrected fractional-dose whitespace handling and the lexical `deny` matcher.
11. Corrected the judge summary's input-file digest to hash file contents instead of its path.

Older evaluation/score reports should be regenerated. Earlier RQ1 budgets must be recalibrated under protocol 3.

## Implemented features

| Component | Implemented behavior |
|---|---|
| Source acquisition | Pinned ACI Hugging Face Parquet mirror, PriMock57 archive, and OMI test/validation downloads; checksums and extraction-path checks; no Figshare downloader. |
| Canonical data | Source IDs/splits/revisions/checksums; normalized conversation and full reference; sequential speaker turns and available timestamps; provenance and warnings; best-effort SOAP parsing without replacing the reference. |
| Study cohort | Deterministic 364/40 split; seeded OMI sampling; exact counts and duplicate/leakage checks; frozen 50-case judge subset; separate ACI official-test reporting; target-free evaluation inputs. |
| Prompting | Dataset-specific OMI/PriMock prompts and three ACI subtype prompts with a fallback; conversation-only model payloads; prompt hashes and reasoning-disabled requests. |
| Local generation | Model discovery or explicit model IDs, local OpenAI-compatible API, retries, 1–64 requests, error/status records, usage/response latency, manifests, and both Gemma/Qwen proposal profiles. |
| RQ1 methods | Shared first draft; direct generation; one feedback call and one revision; nested best-of-N candidate pools and reranking; complete development calibration; 2x/4x/8x targets with a refinement-matched target; frozen N/configuration checks; model-role restrictions. |
| Shared evidence/judging | Conversation facts extracted once; atomic note claims; reusable evidence with prompt/content hashes; blinded common rubric; aligned structured labels; repeat scoring; local development and permission-gated HTTPS provider paths; separate judge/extractor token/cost records. |
| Quality metrics | ROUGE-1/2/L precision/recall/F1; configurable BERTScore and biomedical NER overlap adapters; supplementary lexical dose/unit and negation-marker overlap; unsupported, contradicted, absent, unclear/unassessable claims; completeness, partial/missing facts. |
| Aggregation/statistics | Per-example, dataset, reporting-group, overall and equal-dataset macro outputs; paired conversation-bootstrap intervals; exact coverage checks; judge label agreement/kappa, both score correlations, condition-rank agreement, and repeat consistency. |
| Resource analysis | Raw generator/auxiliary tokens; GPU utilization/memory telemetry; estimated GPU seconds; separate inference API cost; median/P95 reconstructed latency; full-cohort cost points with 50-case judge quality; $0.50/$1/$2 GPU-hour sensitivity; nearest-cost refinement/BoN comparisons; cautious adjacent-gain signals. |
| Integrity/CLI | Acquire/build/generate/RQ1/calibrate/judge/score/evaluate commands; file and content hashes; strict finite values; atomic artifacts; hosted-processing gates; reproducible offline and local-service validation. |

## Remaining validation and scope limits

- **Only Gemma E2B was tested live.** Qwen model IDs, client behavior, and the Qwen-style endpoint were checked with a local HTTP fixture; no running Qwen service was available. The launch scripts pass Bash syntax checks.
- **Hosted providers were not contacted.** Source/API eligibility remains false. Actual GPT-6 Luna, DeepSeek, and Llama provider payload compatibility, pricing, and fixed model versions require validation after the study grants permission.
- **Optional reference models were not run.** The active Python lacks BERTScore, spaCy, and scispaCy. The dedicated `soap` environment has BERTScore 0.3.13 but lacks spaCy/scispaCy. Fixed reference model weights must be selected/installed before final evaluation; `--require-proposal-metrics` rejects an incomplete configuration.
- **Resource measurements are estimates.** GPU seconds integrate sampled utilization and allocate it by token counts. Latency is reconstructed from batched stages; lower-N pools share a maximum-N workload. Neither is independent per-policy end-to-end profiling. Unreported usage from failed/retried requests may also be absent from billed-token estimates. These limits are saved in the RQ1 manifest.
- The frozen configuration records model IDs, prompts and settings; immutable generator weights, serving software/precision, and provider model versions still need to be fixed for the study.
- Full development calibration, the complete evaluation matrix, all three hosted judges, and final RQ1 findings have not been run. Cost-quality **data** are emitted; publication plots are not generated automatically. Speculative decoding/EAGLE-3 (RQ2) is not implemented.
- Lexical dose/negation overlap does not check clinical correctness or negation scope. LLM-judge agreement does not establish clinical accuracy.
