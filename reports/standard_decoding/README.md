# Standard-decoding results

All 4,368 notes across 364 conversations and 12 conditions were evaluated. Each of the three judges scored the same 600 notes on the frozen 50-conversation subset, plus 60 repeats (1,980 valid judgments total).

## Reference metrics (equal-weight dataset means)

| Model | Condition | ROUGE-L | BERTScore F1 | Entity F1 |
|---|---|---:|---:|---:|
| Qwen/Qwen3-4B | best_of_n_n2 | 0.3106 | 0.8754 | 0.5559 |
| Qwen/Qwen3-4B | best_of_n_n4 | 0.3153 | 0.8765 | 0.5658 |
| Qwen/Qwen3-4B | best_of_n_n8 | 0.3209 | 0.8774 | 0.5717 |
| Qwen/Qwen3-4B | direct | 0.3063 | 0.8745 | 0.5473 |
| Qwen/Qwen3-4B | refinement | 0.3131 | 0.8774 | 0.5785 |
| Qwen/Qwen3-8B | direct | 0.3286 | 0.8793 | 0.5670 |
| google/gemma-4-E2B-it | direct | 0.3262 | 0.8819 | 0.5742 |
| google/gemma-4-E4B-it | best_of_n_n2 | 0.3378 | 0.8835 | 0.5829 |
| google/gemma-4-E4B-it | best_of_n_n4 | 0.3369 | 0.8840 | 0.5840 |
| google/gemma-4-E4B-it | best_of_n_n8 | 0.3391 | 0.8839 | 0.5854 |
| google/gemma-4-E4B-it | direct | 0.3366 | 0.8830 | 0.5858 |
| google/gemma-4-E4B-it | refinement | 0.3281 | 0.8817 | 0.5943 |

## Judge metrics (equal-weight dataset means)

| Judge | Model | Condition | Unsupported rate | Completeness |
|---|---|---|---:|---:|
| deepseek/deepseek-v4.1-flash-1017 | Qwen/Qwen3-4B | best_of_n_n2 | 0.1060 | 0.5611 |
| deepseek/deepseek-v4.1-flash-1017 | Qwen/Qwen3-4B | best_of_n_n4 | 0.1042 | 0.6024 |
| deepseek/deepseek-v4.1-flash-1017 | Qwen/Qwen3-4B | best_of_n_n8 | 0.1016 | 0.6160 |
| deepseek/deepseek-v4.1-flash-1017 | Qwen/Qwen3-4B | direct | 0.1230 | 0.5711 |
| deepseek/deepseek-v4.1-flash-1017 | Qwen/Qwen3-4B | refinement | 0.0589 | 0.7503 |
| deepseek/deepseek-v4.1-flash-1017 | Qwen/Qwen3-8B | direct | 0.1366 | 0.6052 |
| deepseek/deepseek-v4.1-flash-1017 | google/gemma-4-E2B-it | direct | 0.0417 | 0.6722 |
| deepseek/deepseek-v4.1-flash-1017 | google/gemma-4-E4B-it | best_of_n_n2 | 0.0225 | 0.7302 |
| deepseek/deepseek-v4.1-flash-1017 | google/gemma-4-E4B-it | best_of_n_n4 | 0.0230 | 0.7526 |
| deepseek/deepseek-v4.1-flash-1017 | google/gemma-4-E4B-it | best_of_n_n8 | 0.0223 | 0.7704 |
| deepseek/deepseek-v4.1-flash-1017 | google/gemma-4-E4B-it | direct | 0.0208 | 0.7131 |
| deepseek/deepseek-v4.1-flash-1017 | google/gemma-4-E4B-it | refinement | 0.0099 | 0.8422 |
| gpt-6-luna | Qwen/Qwen3-4B | best_of_n_n2 | 0.1286 | 0.4695 |
| gpt-6-luna | Qwen/Qwen3-4B | best_of_n_n4 | 0.1348 | 0.5081 |
| gpt-6-luna | Qwen/Qwen3-4B | best_of_n_n8 | 0.1431 | 0.5205 |
| gpt-6-luna | Qwen/Qwen3-4B | direct | 0.1511 | 0.4715 |
| gpt-6-luna | Qwen/Qwen3-4B | refinement | 0.0728 | 0.6756 |
| gpt-6-luna | Qwen/Qwen3-8B | direct | 0.1852 | 0.5195 |
| gpt-6-luna | google/gemma-4-E2B-it | direct | 0.0587 | 0.6321 |
| gpt-6-luna | google/gemma-4-E4B-it | best_of_n_n2 | 0.0402 | 0.6806 |
| gpt-6-luna | google/gemma-4-E4B-it | best_of_n_n4 | 0.0408 | 0.7019 |
| gpt-6-luna | google/gemma-4-E4B-it | best_of_n_n8 | 0.0329 | 0.7231 |
| gpt-6-luna | google/gemma-4-E4B-it | direct | 0.0382 | 0.6664 |
| gpt-6-luna | google/gemma-4-E4B-it | refinement | 0.0173 | 0.8012 |
| meta-llama/llama-3.3-70b-instruct | Qwen/Qwen3-4B | best_of_n_n2 | 0.0134 | 0.9980 |
| meta-llama/llama-3.3-70b-instruct | Qwen/Qwen3-4B | best_of_n_n4 | 0.0207 | 0.9942 |
| meta-llama/llama-3.3-70b-instruct | Qwen/Qwen3-4B | best_of_n_n8 | 0.0169 | 0.9969 |
| meta-llama/llama-3.3-70b-instruct | Qwen/Qwen3-4B | direct | 0.0298 | 0.9955 |
| meta-llama/llama-3.3-70b-instruct | Qwen/Qwen3-4B | refinement | 0.0062 | 0.9978 |
| meta-llama/llama-3.3-70b-instruct | Qwen/Qwen3-8B | direct | 0.0332 | 0.9923 |
| meta-llama/llama-3.3-70b-instruct | google/gemma-4-E2B-it | direct | 0.0095 | 0.9938 |
| meta-llama/llama-3.3-70b-instruct | google/gemma-4-E4B-it | best_of_n_n2 | 0.0131 | 0.9966 |
| meta-llama/llama-3.3-70b-instruct | google/gemma-4-E4B-it | best_of_n_n4 | 0.0057 | 0.9966 |
| meta-llama/llama-3.3-70b-instruct | google/gemma-4-E4B-it | best_of_n_n8 | 0.0019 | 0.9972 |
| meta-llama/llama-3.3-70b-instruct | google/gemma-4-E4B-it | direct | 0.0054 | 0.9960 |
| meta-llama/llama-3.3-70b-instruct | google/gemma-4-E4B-it | refinement | 0.0052 | 0.9986 |

## Incremental scaling findings

| Judge | Model | Budget change | Signal |
|---|---|---|---|
| deepseek/deepseek-v4.1-flash-1017 | Qwen/Qwen3-4B | 1 to 2 | mixed_or_uncertain_gain |
| deepseek/deepseek-v4.1-flash-1017 | Qwen/Qwen3-4B | 2 to 4 | mixed_or_uncertain_gain |
| deepseek/deepseek-v4.1-flash-1017 | Qwen/Qwen3-4B | 4 to 8 | no_detected_incremental_gain |
| deepseek/deepseek-v4.1-flash-1017 | google/gemma-4-E4B-it | 1 to 2 | no_detected_incremental_gain |
| deepseek/deepseek-v4.1-flash-1017 | google/gemma-4-E4B-it | 2 to 4 | mixed_or_uncertain_gain |
| deepseek/deepseek-v4.1-flash-1017 | google/gemma-4-E4B-it | 4 to 8 | no_detected_incremental_gain |
| gpt-6-luna | Qwen/Qwen3-4B | 1 to 2 | mixed_or_uncertain_gain |
| gpt-6-luna | Qwen/Qwen3-4B | 2 to 4 | mixed_or_uncertain_gain |
| gpt-6-luna | Qwen/Qwen3-4B | 4 to 8 | no_detected_incremental_gain |
| gpt-6-luna | google/gemma-4-E4B-it | 1 to 2 | no_detected_incremental_gain |
| gpt-6-luna | google/gemma-4-E4B-it | 2 to 4 | mixed_or_uncertain_gain |
| gpt-6-luna | google/gemma-4-E4B-it | 4 to 8 | mixed_or_uncertain_gain |
| meta-llama/llama-3.3-70b-instruct | Qwen/Qwen3-4B | 1 to 2 | no_detected_incremental_gain |
| meta-llama/llama-3.3-70b-instruct | Qwen/Qwen3-4B | 2 to 4 | no_detected_incremental_gain |
| meta-llama/llama-3.3-70b-instruct | Qwen/Qwen3-4B | 4 to 8 | no_detected_incremental_gain |
| meta-llama/llama-3.3-70b-instruct | google/gemma-4-E4B-it | 1 to 2 | mixed_or_uncertain_gain |
| meta-llama/llama-3.3-70b-instruct | google/gemma-4-E4B-it | 2 to 4 | mixed_or_uncertain_gain |
| meta-llama/llama-3.3-70b-instruct | google/gemma-4-E4B-it | 4 to 8 | no_detected_incremental_gain |

Interpretation: the primary DeepSeek judge gives refinement lower mean unsupported-claim rates and higher mean completeness than direct or best-of-N for both full-method generators. Best-of-N gains depend on metric and budget; the paired intervals do not establish one universal plateau. Llama gives near-ceiling completeness scores and differs materially from the other judges. These are evaluator outputs, not validated clinical accuracy.

## Analysis and artifacts

- [Scaling by generated-note count](generation_note_count.png) and [measured cost](mean_cost_usd.png).
- [Median latency](latency.png), with median/p95 values in resources.csv.
- Paired bootstrap CSVs contain 2,000-resample, nominal 95% intervals, by dataset and equal-weight macro-average.
- Incremental gain signals compare direct and best-of-N at N=1,2,4,8; refinement is a separate two-note condition. No detected gain is not proof of equivalence or a universal plateau.
- Cost sensitivity at $0.50/$1/$2 per GPU-hour is in cost_quality_points_by_judge.csv. Judge/extractor spending is separate from generation-method cost.
- Three-judge agreement, correlations, rankings, and repeat consistency: data/evaluations/standard_judges_v1/three_judge_scores.json.

## Metric and measurement limits

BERTScore uses pinned RoBERTa-large, layer 17, with its standard 512-token limit; long notes can be truncated for this metric. Biomedical overlap uses en_ner_bc5cdr_md 0.5.4 (chemicals and diseases), not a complete symptom or medication-correctness evaluator. Doses and negation lexical checks are supplementary. GPU seconds allocated to individual requests are estimates from sampled device activity. Llama provider changes and interrupted requests with unknown billing remain in the audit journals. Judge agreement does not establish clinical validity.

This report covers standard decoding only. Speculative decoding remains outside its scope.
