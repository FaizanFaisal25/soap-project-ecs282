# RQ1 protocol v4: fixed note-count inference budgets

The current [protocol-v5 runbook](full_inference_runbook.md) retains these budgets and adds concurrency 32, request telemetry, and resumable draft/completion phases.

This amendment records the user's instruction to define inference budget by the number of generated notes: **N=2, 4, and 8**, with **temperature 0.8 for all four local note generators**. It replaces the proposal's dollar-cost-calibrated N selection. The original proposal PDF is unchanged.

## Conditions

| Condition | Generator notes charged per conversation | Output |
|---|---:|---|
| Direct | 1 | Shared first draft |
| Refinement | 2 | One first draft plus one revision |
| Best-of-2 | 2 | Selected from candidates 1–2 |
| Best-of-4 | 4 | Selected from candidates 1–4 |
| Best-of-8 | 8 | Selected from candidates 1–8 |

Gemma E4B and Qwen3-4B receive all five conditions. Gemma E2B and Qwen3-8B remain direct-only evaluation baselines. Every generator request, including direct drafts and revisions, uses temperature 0.8 by default. RQ1 evaluation requires 0.8. Structured feedback/reranking and evaluation calls retain their separate fixed sampling settings.

The first candidate is shared with direct and refinement. Generate only seven additional candidates to obtain the eight-note pool. The 2- and 4-note pools are prefixes of the 8-note pool, and each pool receives a separate reranking call. The first draft is charged to every condition that uses it, but is physically generated once within the RQ1 run.

Feedback and reranking responses are not SOAP note generations and do not count toward N. Their tokens, costs, and latency remain recorded. Refinement uses two generator notes, but is a separate method from best-of-2. Retries may cause extra provider work beyond these logical generation counts; manifests document that measurement limit.

## Evaluation inference counts

| Model | Drafts | Revisions | Unique local note generations | Final condition outputs |
|---|---:|---:|---:|---:|
| Gemma E4B | 2,912 | 364 | 3,276 | 1,820 |
| Qwen3-4B | 2,912 | 364 | 3,276 | 1,820 |
| Gemma E2B | 364 | 0 | 364 | 364 |
| Qwen3-8B | 364 | 0 | 364 | 364 |
| Total | 6,552 | 728 | 7,280 | 4,368 |

These counts cover the 364 evaluation conversations and exclude development, failed/retried requests, judge inference, and the separate RQ2 speculative-decoding run. Generation-time GPT-6 Luna contributes 728 feedback calls and 2,184 reranking calls across the two full-method models. A separate standalone `generate` run is not automatically reused by `rq1-run`; use the shared-draft runner to obtain these counts.

## Development and reproducibility

N is fixed before running any data. The 40 OMI development conversations remain available for prompt, rubric, workflow, and serving validation. No pilot cost optimization or adjustment toward refinement cost is needed. No development budget file is required for evaluation.

The optional `rq1-freeze-budgets` command now records the fixed N values and a validated full-development configuration. Observed USD costs are diagnostic only and can be unavailable. Supplying that optional snapshot makes the runner verify matching model, prompt hashes, sampling, concurrency, hardware, and price settings. Protocol-v3 snapshots are rejected.

## Reporting

Rows and manifests label the budget basis as `generated_note_count`. Each condition records its charged note count; manifests also record the number of unique generator notes executed. Temperature and the protocol version remain in the manifest.

Reference-metric aggregates retain the note count. Judge-based scaling analysis compares direct and best-of-N in the order **1 → 2 → 4 → 8** using paired differences, without requiring GPU-cost measurements. Refinement is compared as a separate two-note method. Existing dollar-cost curves remain available as additional measured-efficiency views; the fixed N values do not imply equal tokens, GPU time, latency, or dollar costs across models.

The current tests verify fixed N selection despite reversed observed dollar costs, nested candidate pools, nine generator calls and four auxiliary calls per full-method conversation, temperature 0.8 in generator requests, evaluation without a pilot budget file, and count-axis analysis independent of GPU measurements.
