# Final study results

These files are the aggregate results for the paper. The study evaluates the same 364 conversations under 17 conditions and uses a matched Qwen3-4B baseline for the standard versus EAGLE-3 comparison.

- [statistics.json](statistics.json) contains condition means, paired contrasts with confidence intervals and adjusted two-sided bootstrap p-values, cost and latency estimates, the speculative-depth pilot, and agreement between DeepSeek and GPT-6 Luna. It includes checksums for the audited analysis inputs. The comparisons with the one-draft baseline in Figure 3 use a joint adjustment across methods, models, and both DeepSeek scores.
- [by_dataset.csv](by_dataset.csv) contains results for each dataset, the pooled cohort, and the separate official ACI-Bench test subset. Pooled means in this CSV weight individual cases equally. The paper's primary condition means in the JSON give each dataset equal weight.

Run the commands below from the repository root with Python 3.11 or newer. The analysis requires the audited local records under `data/runs/qwen4_decoding_study_v1/evaluation/`. It verifies that audit before regenerating the results, plots, and LaTeX tables. The methodology diagram can be regenerated on its own. Neither script makes inference requests.

```bash
python -m pip install numpy scipy 'matplotlib>=3.7'
python scripts/analyze_paper.py
python scripts/draw_methodology.py
```

Figures and LaTeX tables are written to the local `final_paper/` authoring directory. The aggregate results contain no conversation transcripts, reference notes, or generated note text.
