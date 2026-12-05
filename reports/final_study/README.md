# Final study results

These files are the aggregate results for the paper. The study evaluates 364 conversations across 17 main conditions. The matched Qwen3-4B comparison runs standard decoding and EAGLE-3 at limits of 16 and 64 concurrent local requests.

- [statistics.json](statistics.json) contains condition means, paired contrasts, two-load cost and latency estimates, and agreement among DeepSeek, GPT-6 Luna, and Gemini 3.8 Flash on the same 850 notes. The comparisons with the one-draft baseline in Figure 3 use a joint adjustment across methods, models, and both DeepSeek scores. The decoding resource comparisons adjust jointly across both loads, methods, latency, and the three GPU price assumptions.
- [by_dataset.csv](by_dataset.csv) contains results for each dataset, the pooled cohort, and the separate official ACI-Bench test subset in the main evaluation. Pooled means in this CSV weight individual cases equally. The paper's primary condition means in the JSON give each dataset equal weight.

Run the commands below from the repository root with Python 3.11 or newer. The analysis reads the audited records under `data/runs/qwen4_decoding_study_v1/evaluation/` and `data/runs/qwen4_decoding_study_c16_v1/evaluation/`. The first directory includes the Gemini evaluation under `gemini_flash_v1/`. Both scripts run offline. The methodology diagram can be regenerated on its own.

```bash
python -m pip install numpy scipy 'matplotlib>=3.7'
python scripts/analyze_paper.py
python scripts/draw_methodology.py
```

Figures and LaTeX tables are written to the local `final_paper/` authoring directory. The aggregate results contain no conversation transcripts, reference notes, or generated note text.
