#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="/home/faizanf/miniconda3/envs/monofacts/bin:$PATH"
export HF_HOME=/data2/faizanf/hf HF_HUB_CACHE=/data2/faizanf/hf/hub
export CUDA_VISIBLE_DEVICES=0 VLLM_USE_V2_MODEL_RUNNER=0
export FLASHINFER_WORKSPACE_BASE=/data2/faizanf/flashinfer_workspace
exec /home/faizanf/miniconda3/envs/monofacts/bin/vllm serve Qwen/Qwen3-4B \
 --host 127.0.0.1 --port 8010 \
 --revision 1cfa9a7208912126459214e8b04321603b3df60c \
 --tokenizer-revision 1cfa9a7208912126459214e8b04321603b3df60c \
 --download-dir /data2/faizanf/vllm-models --dtype bfloat16 --generation-config vllm \
 --enable-request-id-headers --enable-prompt-tokens-details \
 --gpu-memory-utilization 0.97 --max-model-len 32768 --max-num-seqs 64 \
 --async-scheduling --reasoning-parser qwen3 \
 --speculative-config '{"method":"eagle3","model":"/data2/faizanf/hf/hub/models--AngelSlim--Qwen3-4B_eagle3/snapshots/fd331e59626c8e95c392381a16ee59d518727fbb","num_speculative_tokens":2,"draft_tensor_parallel_size":1}'
