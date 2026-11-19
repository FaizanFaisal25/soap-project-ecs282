# Standard-decoding inference runbook

This profile reproduces the initial standard-decoding wave. The paper uses the
fresh matched Qwen3-4B standard run from the final decoding study for its Qwen3-4B
comparisons. The other three models use outputs from this wave.

Preparation sends **zero inference requests** and makes no HTTP calls. It reads the original frozen cohort, cached tokenizers, installed package versions, GPU inventory, and current server process arguments. It does not load model weights, restart servers, or run warmup prompts.

The tracked profile is `configs/rq1_full_run.json`. The prepared artifacts are under ignored `data/runs/rq1_v5_c64/`.

## Fixed profile

| Setting | Value |
|---|---|
| Evaluation conversations | 364: 207 ACI-Bench, 57 PriMock57, 100 OMI |
| Main models | Gemma E4B on GPU 2; Qwen3-4B on GPU 4 |
| Direct-only models | Gemma E2B on GPU 3; Qwen3-8B on GPU 5 |
| Candidate budgets | N=2/4/8; the shared direct draft counts as candidate 1 |
| Temperature | 0.8 for every generator draft and revision |
| Other generator sampling | top-p 1, top-k disabled, min-p 0, repetition penalty 1; presence/frequency penalties 0 |
| Seed | 282, with deterministic per-conversation/per-operation request seeds |
| Concurrency | At most 64 outstanding requests per local model endpoint |
| Shared auxiliary endpoint | At most 64 across both main-model jobs combined |
| Serving context | 32,768 tokens, with 4,096 maximum output tokens |
| Precision | bfloat16 |
| Model and tokenizer revisions | Immutable cached revisions in the profile |
| Optional reasoning | Disabled for generator and auxiliary calls |

The four independent local endpoints can collectively have up to 256 outstanding requests. Requests fill available slots continuously; the final partial group does not generate filler requests.

The offline audit found maximum direct-input lengths of **6,199 tokens for Gemma** and **5,668 for Qwen**. Current servers originally had an 8,192-token context. That is insufficient to reserve a full revision prompt containing transcript, first draft, feedback, and output allowance. The prepared serving context is 32,768. Every actual local request is tokenized again before sending; an overflow fails without truncating the conversation. Truncated completions and missing token usage also fail rather than becoming valid notes.

## Prepared artifacts

- `prepared.json`: input/code/serving-script/prompt hashes, pinned profile, software versions, GPU UUIDs/driver, cohort artifact hashes, counts, and current readiness blockers.
- `run_plan.json`: frozen copy of the requested run settings.
- `prompts.json`: complete generator templates and auxiliary prompts for reproducibility.
- `token_audit.json`: exact direct-input token counts for every model/conversation using cached tokenizers.
- `restart_servers.sh` and `start_servers.sh`: future server activation commands; preparation does not run them.
- `run_drafts.sh` and `run_complete.sh`: future explicit inference commands.

Changing code, serving scripts, input selection, or frozen settings requires preparing again. Resume checks also verify the generator configuration. An API-eligibility approval alone can change later without invalidating unchanged saved drafts. Hosted calls still require both cohort-level and record-level approval.

## Request logging

Each model has an append-only, fsynced `requests.jsonl` journal and an exclusive lock. Successful operations have content checksums and can be reused by `--resume`. A request failure cancels work that has not started; in-flight successes are retained. Completed output files are not silently overwritten.

| Category | Recorded information |
|---|---|
| Identity | Model, example/dataset ID, stage, candidate index, operation ID, unique attempt ID, server request ID, response ID, returned model, provider fingerprint when present |
| Reproducibility | Full messages/payload, prompt hashes/version, actual seed, sampler arguments, input hashes, model/tokenizer revisions, code and serving fingerprints |
| Individual timing | Queued, worker-start, HTTP-send and finish UTC timestamps; independent monotonic HTTP duration; client executor wait; shared-endpoint wait; logical request duration including retries |
| Streaming | Time to first nonempty content chunk, first/last content timestamps, chunk count, mean/p95 inter-content-chunk gaps; JSON-only providers have null first-content timing |
| Tokens | Raw provider usage plus normalized input/output counts; cached input and reasoning-output details when provided; all candidate, revision, feedback, and selection usage |
| Completion/failure | Finish reason, HTTP status, output text/JSON, retry/backoff events, attempt errors, truncation, semantic validation failures, incomplete attempts, and unknown usage |
| Throughput and summaries | Actual new/reused request counts, stage wall time and throughput, individual response median/p95, and successful logical-request timing |
| Device measurements | Timestamped utilization, memory, power, temperature, SM clock; sampled peak memory; active-GPU utilization integral, device wall seconds, and estimated energy |
| Server diagnostics | Before/after Prometheus snapshots for local GPU stages, including available queue, prefill, decode, cache, running/waiting, and token counters |
| Costs | Known physical token totals across attempts; separate per-condition token charges for shared drafts; local GPU estimates and configured auxiliary prices; unknown usage explicitly marked |

No API key or authorization header is saved. Full messages and notes remain local under ignored data paths.

Individual request duration is measured from that request's own HTTP interval, never by dividing batch duration by 64. Local queue waits are separate. **Concurrency still affects server queueing and GPU contention**, so these observations cannot be transformed into unloaded latency. First-content and chunk timings are client observations, not exact server token timestamps; chunks can contain multiple tokens.

Direct-note latency is one request duration. Refinement reconstructs draft + feedback + revision. Best-of-N reconstructs the maximum candidate duration + reranking, representing candidates running in parallel. These are reconstructed method critical paths, not separately executed policy benchmarks. All raw request timestamps remain available for alternative analysis. Median/p95 summaries do not erase individual measurements.

GPU samples are device-wide. Allocating an active-GPU utilization integral to requests by token count is an estimate, not request-level CUDA profiling. Sampled peak memory includes the resident server/KV cache and can miss brief peaks. Both the raw samples and device wall time are retained. Unknown failed-attempt usage is not silently counted as zero billed work. Warmup/compilation effects can appear in observed timings; no hidden warmup API requests are added by this plan.

## Phases and exact request counts

| Model | Initial draft requests | Later revision requests | Local requests total | Hosted feedback | Hosted reranking |
|---|---:|---:|---:|---:|---:|
| Gemma E4B | 2,912 | 364 | 3,276 | 364 | 1,092 |
| Gemma E2B | 364 | 0 | 364 | 0 | 0 |
| Qwen3-4B | 2,912 | 364 | 3,276 | 364 | 1,092 |
| Qwen3-8B | 364 | 0 | 364 | 0 | 0 |
| Total | 6,552 | 728 | 7,280 | 728 | 2,184 |

The initial `drafts` phase sends **6,552 local generation requests and no hosted calls**. Main-model outputs are complete eight-candidate pool artifacts. Direct-only models already produce their final notes.

The `complete` phase resumes the same journals, reuses all initial drafts, and adds **728 local revision requests** and **2,912 hosted GPT-6 Luna requests**. It produces 4,368 final RQ1 condition outputs across all models. Total study generation/auxiliary HTTP requests are **10,192**, excluding retries. Evaluator judges are not called by either phase.

These counts exclude the 40 development conversations and any development checks, retries, and the separate RQ2 speculative-decoding experiment. RQ2/EAGLE remains a separate implementation/run; this profile does not claim speculative-decoding acceptance statistics or paired RQ2 results. BERTScore/biomedical NER model choices and hosted evaluator versions must be fixed before their later evaluation stage; they do not block generating and saving the notes.

## Standard completion launch

The standard completion phase followed the 6,552-request draft phase.
GPT-6 Luna supplies feedback
and reranking through OpenAI with reasoning disabled and up to 64 concurrent
requests. Its recorded rates are $0.10/$0.50 per million input/output tokens.
Local revisions use temperature 0.8 and the existing pinned model servers.

The authorization receipt is
`data/runs/rq1_v5_c64/external_processing_authorization.json`. Updating the cohort's
external-processing flag rebuilt and validated the processed artifacts; frozen
inputs, targets, selections, and generation metadata were verified unchanged.
The previous configuration and processed artifacts are preserved under the archive
path in that receipt. The passing live pilot is required before execution.

The persistent session is `soap-standard-experiments`. Its runner loads only API
key variables from `.env` without placing secrets in shell arguments or logs:

```bash
bash scripts/run_standard_experiments.sh
```

That command resumes the prepared completion phase. Do not start a second copy
while the tmux session is running. Monitor from the repository directory with:

```bash
watch -n 5 bash scripts/monitor_inference.sh
```

Progress includes 6,552 cached operations and 3,640 new operations, for 10,192 total.
The monitor separates cached work from completions in this launch and estimates
remaining time using this launch's observed throughput. Feedback, revision, and
reranking speeds differ, so the ETA remains approximate. `supervisor.log` contains
the run output, and request journals retain per-request timing, usage, errors, and
checkpoint results. Final evaluator judging and RQ2 speculative decoding are later
phases.

Activate the study environment before preparing or launching a run. The scripts
use Python from the active environment. `SOAP_PYTHON` can select another interpreter.
Preparation resolves the pinned model snapshots from the Hugging Face cache.
Set `HF_HUB_CACHE` when the snapshots are stored outside the default cache.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  python -m soap_data.cli prepare-inference \
  --project-root . --plan configs/rq1_full_run.json --output data/runs/rq1_v5_c64
```

Prepared server and lower-level phase commands are:

```bash
bash data/runs/rq1_v5_c64/restart_servers.sh
# Allow server startup/warmup to complete, then:
bash data/runs/rq1_v5_c64/run_drafts.sh
# For an interrupted initial run, add --resume.
# The supervised wrapper above also loads .env and updates progress/ETA.
```

Offline tests use fake streams and mocked model calls only. They cover concurrency 64, individual timing versus queue wait, checkpoint replay and missing-request recovery, checksum/lock validation, retries and unknown usage, truncation rejection, context guards, fixed N accounting, CLI routing, and preparation making zero inference calls.

## Current Qwen3-8B artifacts

Use `data/runs/rq1_v5_c64/qwen_8b/notes.jsonl` for evaluation and the adjacent
`requests.jsonl` for checkpoint resume. All 364 notes completed successfully at the
4,096-token output limit. The manifest contains the current output and journal hashes.

`measurements.json` records directly timed generation-stage wall time, individual
request accounting, sampled device-window duration, and estimated active GPU time.
`frozen.json` records software, serving configuration, and input/source hashes;
`hardware.json` records the GPU identity. Per-note GPU allocations are estimates.
Use a consistent timing/cost basis when comparing models. Generation-stage wall time
excludes server startup and includes stage execution/sampling overhead.

## Auxiliary readiness requirement

The `complete` phase requires `auxiliary.readiness_report` in the plan to point to a
passing live audit matching the current feedback, revision, and reranking prompts,
feedback-contract code, model, and endpoint. Missing/stale/failed workflow reports block the
prepared full run. Student quality/adherence findings are study outcomes and do not
block readiness or receive automatic parser penalties. The prerequisite audit is
generated by [audit_auxiliary_pilot.py](../scripts/audit_auxiliary_pilot.py).
