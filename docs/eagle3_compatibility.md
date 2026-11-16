# Live EAGLE-3 compatibility validation

The installed monofacts vLLM build `0.1.dev17366+gdfff0c2a9.cu129` successfully
served Qwen3-4B with AngelSlim's EAGLE-3 draft on one RTX PRO 4500 Blackwell GPU.
The isolated endpoint is `http://127.0.0.1:8010/v1`, GPU 0, in tmux session
`soap-eagle3-validation`. Existing model servers were left running.

Target revision: `1cfa9a7208912126459214e8b04321603b3df60c`.
Draft revision: `fd331e59626c8e95c392381a16ee59d518727fbb`.
The launcher is `scripts/start_eagle3_validation.sh`.

The initial launch accidentally selected system CUDA 12.0 and failed FlashInfer's
architecture detection. Prepending monofacts/bin selects CUDA 12.9, matching the
working servers, and fixes startup without package changes. Async scheduling,
bfloat16, a 32,768-token context, and max_num_seqs=64 were enabled.

The synchronized batch sent 64 actual study conversations, including long inputs
and all datasets (30 ACI-Bench, 33 PriMock57, 1 OMI). Every request returned HTTP200
and finish_reason=stop, with temperature0.8, output cap4096, thinking disabled,
and no returned reasoning content. Wall time was 40.79 seconds. This exercises
64 concurrent client requests, not 64 sequences each filling the entire 32K context.
The counter deltas recorded 26,858 proposed and 10,052 accepted draft tokens:
37.43% acceptance, proving speculative execution was active. No server OOM or
preemption message was observed. Server logs also warn that the default speculative
batch-token budget is 2048; tune/freeze this for the later matched performance study.

Three greedy standard-versus-speculative text comparisons differed. Repeating the
standard baseline alone also changed one of the three outputs. Operational support
passes; exact text equivalence does not. This is compatible with vLLM's documented
numerical nondeterminism, but these checks do not isolate its precise cause or prove
quality/distribution equivalence. Speedup also requires a matched benchmark.
See https://docs.vllm.ai/en/latest/features/speculative_decoding/ .

Raw requests, responses, errors, token usage, durations, metric snapshots, baseline
comparisons and report JSON are under `data/evaluations/eagle3_validation/`.
The failed first launch is retained as `server_wrong_compiler.log`. These are
validation artifacts, separate from the study's generation/evaluation outputs.
