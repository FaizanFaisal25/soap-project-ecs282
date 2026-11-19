# Frozen 64-conversation performance pilot

The timing pilot uses 64 evaluation conversations: 36 ACI-Bench, 10 PriMock57,
and 18 OMI Health. These are proportional allocations
from the original 207/57/100 evaluation composition, rounded to 64 total.

The authoritative IDs, provenance, token lengths, and artifact checksums are in
`configs/performance_pilot_v1.json`. Materialized inputs and metadata are under
`data/processed/performance_pilot_v1/`. No reference notes are included there.

Selection uses seed 282 and the pinned Qwen3-4B tokenizer with the actual
dataset-specific first-draft prompts and thinking disabled. Within each dataset,
records are ordered by rendered prompt length and stable ID, then divided into
four disjoint rank quartiles. Dataset quotas are allocated across these bins using
largest remainders, with seeded SHA256 tie-breaking. Seeded hash ordering chooses
records without replacement within each bin. References, generated notes, judge
results, and quality scores do not enter selection.

All 64 inputs fit the 32,768-token context with a 4,096-token output reservation;
selected prompt lengths range from 609 to 3,949 tokens. This is a representative
performance sample, not a worst-case full-context stress test. Use the same frozen
64 inputs for every pilot configuration. Repeated runs may be used for timing
stability; they do not represent additional independent conversations.

This subset is for timing, throughput, memory, and speculative acceptance checks.
The original 364-case evaluation set, 50-conversation judge subset, reference
artifacts, and 40 OMI development records retain their memberships. Because the
performance pilot draws from evaluation inputs, disclose that reuse in the study.

Activate the study environment and set `HF_HUB_CACHE` if the pinned models are
in a nondefault cache. The runner uses `vllm` from that environment. Set
`SOAP_VLLM` to select a different vLLM executable or `SOAP_VLLM_CACHE` to
select a separate model download cache.

Reproduce and verify the cohort without running inference:

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 \
  python scripts/freeze_performance_pilot.py
```

Reproduction refuses to replace a changed frozen manifest or changed pilot inputs.
The selected membership was reproduced and verified against source/build hashes.
Freezing this subset makes no model or hosted API calls.

The original nine-configuration run is in `data/runs/qwen4_spec_pilot_v1/`.
The EAGLE-3 K=3 extension at batch-token budget 2048 uses
`data/runs/qwen4_spec_pilot_k3_v1/`. Both use temperature 0.8, 4096 output tokens,
32768 context tokens, bfloat16, thinking disabled, GPU memory utilization 0.90,
and 64 concurrent requests. Each configuration logs one warm-up separately.
The extension uses the same frozen inputs, prompts, target/draft revisions and
per-example seeds. Timing comparisons are single-batch observations; the
extension runs alone on one GPU, whereas the original matrix ran in waves.

To execute the K=3 extension in a fresh output directory:

```bash
PYTHONPATH=src python \
  scripts/run_qwen4_spec_pilot.py --gpus 1 \
  --configurations eagle3_k3_b2048 \
  --output-dir data/runs/qwen4_spec_pilot_k3_v1
```

Monitor the extension (read-only):

```bash
./scripts/monitor_qwen4_spec_pilot.sh data/runs/qwen4_spec_pilot_k3_v1
```

The subsequent K=1 and K=5 extensions at budget 2048 run sequentially on GPU 1,
matching the K=3 extension's settings and load. Each uses the same 64 cases
and one separately logged warm-up. Their artifacts are under
`data/runs/qwen4_spec_pilot_k1_k5_v1/`.

```bash
PYTHONPATH=src python \
  scripts/run_qwen4_spec_pilot.py --gpus 1 \
  --configurations eagle3_k1_b2048 eagle3_k5_b2048 \
  --output-dir data/runs/qwen4_spec_pilot_k1_k5_v1
```

```bash
./scripts/monitor_qwen4_spec_pilot.sh data/runs/qwen4_spec_pilot_k1_k5_v1
```
