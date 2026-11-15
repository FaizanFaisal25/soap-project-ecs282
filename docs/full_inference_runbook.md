# Prepared full inference: RQ1 protocol v5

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

## What is left before starting

1. **Activate the prepared serving contract.** The four existing servers must be restarted with the pinned revisions, 32K context, 64-sequence capacity, bfloat16 precision, request-ID response headers, and cached prompt-token reporting. Weights for all four revisions are already cached. The prepared restart command targets only matching servers owned by this user and waits for GPU memory to be released before launching replacements in a persistent tmux session. Preparation has not stopped or restarted them. Wait for startup/warmup to finish; execution verifies server arguments and GET `/models` identities before submitting any study requests.
2. **For refinement/selection only:** configure the GPT-6 Luna provider URL, key environment variable, and verified input/output rates; review external-processing terms, record approval in cohort config, and rebuild metadata with matching approval. Re-prepare after editing the profile. Initial drafts can be generated with external processing disabled and reused later. A provider compatibility check has not been run because inference remains deferred.
3. **Give the instruction to start.** No full or smoke inference has been run as part of this preparation.

Offline preparation can be repeated with:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  /home/faizanf/miniconda3/envs/monofacts/bin/python -m soap_data.cli prepare-inference \
  --project-root . --plan configs/rq1_full_run.json --output data/runs/rq1_v5_c64
```

After authorization, the prepared commands are:

```bash
bash data/runs/rq1_v5_c64/restart_servers.sh
# Allow server startup/warmup to complete, then:
bash data/runs/rq1_v5_c64/run_drafts.sh
# For an interrupted initial run, add --resume.
# Once hosted auxiliary processing is configured and approved:
bash data/runs/rq1_v5_c64/run_complete.sh
```

Offline tests use fake streams and mocked model calls only. They cover concurrency 64, individual timing versus queue wait, checkpoint replay and missing-request recovery, checksum/lock validation, retries and unknown usage, truncation rejection, context guards, fixed N accounting, CLI routing, and preparation making zero inference calls.
