# Standard-decoding evaluator run

The project owner authorized the two remaining evaluator models on November 15,
2026 (Pacific time). The persistent session is `soap-standard-judges` and its
artifacts are under `data/evaluations/standard_judges_v1/`.

The frozen 50 conversations contain 600 notes across the 12 completed standard
conditions. DeepSeek V4.1 Flash 1017 and Llama 3.3 70B each score all 600 notes and
repeat 60 judgments: all 12 conditions for five deterministic conversations,
stratified as two ACI-Bench, one PriMock57, and two OMI Health. Both judges receive
the same repeat IDs, complete transcripts/notes, conversation facts, note claims,
and rubric. Generator and method identities are excluded from API payloads.

GPT-6 Luna prepares the shared evidence once: 50 conversation fact lists and 600
candidate claim lists. This is extraction, separate from its future final judging.
The OpenRouter endpoint has a global cap of 64 concurrent requests across both
judges. DeepSeek uses up to 64 workers and the current Llama routing uses 32.
Optional reasoning remains disabled. DeepSeek is pinned; Llama can fall back among
the tested AkashML, Parasail, and CoreWeave routes. Live endpoint prices are checked
against the profiles before requests begin, with a $0.75/M routing ceiling for
both input and output. Per-response provider-reported costs are required.
Each extraction/judge response has an 8,192-token output cap, independent of the
student generation cap. Truncated completions fail explicitly.

```bash
watch -n 5 bash scripts/monitor_judges.sh
```

Progress shows shared extraction, each judge, active requests, HTTP errors,
unresolved validation failures, and an approximate ETA. For the run log:

```bash
tail -f data/evaluations/standard_judges_v1/supervisor.log
```

Use the dedicated monitor above for completion estimates: it follows the slowest
unfinished stage, rather than combining the fast DeepSeek and slower Llama rates.
The updated runner also computes `estimated_finish_at_utc` from the slowest stage.

An initial Llama rate-limit interruption preserved all 650 extractions and 66
DeepSeek judgments before resuming. Its configuration/log snapshot and concurrency
amendment are in `interruptions/llama_rate_limit_1/`. One DeepSeek and 62 Llama
in-flight attempts had no collected response when stopped; their journals explicitly
record unknown billed usage rather than assigning zero cost. Successful results
were reused. HTTP error counters retain previous attempts, while pending retries
clear as the corresponding operations succeed.

After DeepInfra failed again at four workers, the owner authorized multiple
providers. All three new routes passed synthetic strict-schema checks with zero
reasoning tokens. The 101 successful Llama judgments were exported from the
checksum-verified original journal, then revalidated against the same model, prompt
versions, evidence, notes, inputs, labels, and repeat plan before import into
`llama_routing_v2/judging.requests.jsonl`. Original journals remain intact. Imported
records include source hashes and original cost values; their labels are preserved
and costs use the retained provider-reported amounts. Imported work does not inflate
the new run's throughput/ETA. The full amendment and prior source/configuration
snapshots are in `interruptions/provider_routing_v2/`.

Current monitor counters refer to the active checkpoint segment; earlier DeepInfra
errors remain in the original `llama/judging.requests.jsonl`. If provider fallback
still encounters HTTP 429/502/503/504 or timeout failures, the supervisor can resume
up to eight times after 60-second cooldowns, recording every recovery. Malformed
JSON and label-format failures can also trigger bounded recovery, without a numeric
penalty. HTTP-200 responses with a provider `finish_reason=error` are rejected and
retried at transport level; their partial responses and billed usage are retained.
It reuses validated checkpoints rather than repeating successful judgments.

Every validated operation is checkpointed with a checksum and configuration hash.
The journals retain requests, raw responses, provider IDs, raw token usage/cost,
per-attempt timing, retries, and validation failures. Formatting/validation failures
never become lower note scores. Label arrays are aligned by their explicit IDs;
missing, duplicated, extra, or invalid labels fail validation.

Only after an interruption, resume with the same frozen code/configuration:

```bash
PYTHONPATH=src /home/faizanf/miniconda3/envs/monofacts/bin/python -u \
  scripts/run_judge_experiments.py --resume
```

Completed judge JSONL files contain 660 records each. The corresponding
`base_judgments.jsonl` files contain the 600 first judgments and must pass exact
50-conversation coverage for every condition. Base scores are saved separately
from scores including the planned partial repeats. Combined scores report agreement
and repeat consistency for the two completed judges. Judge/extraction spending
remains separate from generation-method cost curves.

This run covers the existing standard conditions. The five future speculative
conditions and GPT-6 Luna's final scoring remain separate work. The full proposal's
850 notes per judge therefore do not describe this run's 600-note scope.

All 91 offline tests pass, including durable recovery after an invalid provider
response, zero-call checkpoint replay, repeat-subset isolation, label alignment,
validated checkpoint imports, provider-reported cost accounting, and recovery from
a partial HTTP-200 provider network error.
