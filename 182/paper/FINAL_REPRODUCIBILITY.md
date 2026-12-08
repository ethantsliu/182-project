# NanoGPT optimizer-kernel study: final paper archive

## Build or reproduce

Upload `NanoGPT_Final.zip` as a new Overleaf project and select root `main.tex` (pdfLaTeX). The compiled `main.pdf` is included. The archive is self-contained for compiling the report; it is not a copy of the training code or raw GPU logs.

To regenerate the revised figures and numerical summaries from the included CSVs, run from this directory:

```bash
python -m pip install numpy matplotlib scipy
python make_review_figs.py > paired_stats.txt
python make_followup_fig.py
latexmk -pdf main.tex
```

The original four appendix figures (`fig_bench`, `fig_maps`, `fig_profile`, `fig_profile_late`) are retained as static assets; their upstream generator is `182/paper/make_figs.py` in the training repository. Running that generator may overwrite revised PNGs, so run the two scripts above afterward. The LaTeX table bodies are transcribed rather than generated dynamically.

## Data provenance

| Local input | Source | Used for |
|---|---|---|
| `overview_bench_input.csv` | `182/results/raw/bringup-1119/bench.log`, matrix/update MLP `gram222s` rows; retrieved directly from GitHub | Figure 1(a) medians and marginal percentile-ratio envelopes |
| `followup_runs.csv` | Supplied four-arm run summary, including excluded seed-99 warm-ups | Figure 1(b), Figure 10, Table 4 and Appendix K |
| `paired_input.csv` | Original `182/results/runs.csv` | Paired timing figure |
| `sweep_input.csv` | Original `182/results/raw/jobs/qlabs-13354/sweep.log` | Shape sweep figure |
| `curve_input.csv` | Original `182/results/tables.md`, B2c rounded means/SDs | Loss curves |

The original training repository is https://github.com/ethantsliu/182-project. Figure 1(a) uses descriptive envelopes `[base_p10/alt_p90, base_p90/alt_p10]`; these are neither paired speedup quantiles nor confidence intervals. Figure 1(b) uses nominal 95% paired Student-t intervals from four fresh seeds on one node. The two interventions are MLP-only. No new GPU measurements were introduced in this revision.

## Follow-up experiment

Commit `39a5ce1`, PyTorch 2.10.0+cu128, Triton 3.6.0; eight H100s on one node. Seeds 14–17 are one balanced rotation; seed 99 warm-ups are excluded. Seeds 18–21 were the same rotation again and were stopped before launch, so they never trained. `train_time_s` is the endpoint, not job wall time. A/B/C all reach the target; D is timing-only. The archived summary gives A–D 205.0 ms and A–B 56.7 ms; the mean per-seed fraction of the removal saving captured is 27.3%. The two component contrasts have intervals crossing zero.

The raw logs are in the repository at `182/results/mlp-cublas-20261208T004523/` (`runs.csv`, `summary.txt`, `stdout/*.out`, `trainer/`). The seed-18 stdout files are the refused launches (`SEED_CUT`, no training), not measurements. `followup_runs.csv` is the measured summary of those logs.

`182/run_followups.sh` is the launcher that ran this block (seeds 14–17). `run_followups_4seed.sh` is a short reconstruction of the same schedule. GPU commands must be run from the training repository root, inside the Ubuntu 24.04 image named in `182/run_followups.sh`.

## Publish to GitHub

The revised manuscript, figures, scripts, CSVs, and the follow-up logs are in this repository. `182/paper/publish_to_repo.sh` only stages a local checkout; it is not needed to read the files already committed here. See `182/PAPER_SCOPE.md` for the separation of report dependencies from unrelated experiment folders.

## Remaining scientific limitations

The matched four-arm experiment addresses the MLP-only removal and eight-GPU cuBLAS requests. The underlying scheduling/overlap mechanism remains unresolved without matched distributed traces. A larger randomized timing confirmation is optional and was not executed. The authors should confirm the factual AI-use disclosure; no author attestations were added by this revision. The follow-up logs are already in `182/results/mlp-cublas-20261208T004523/`.

`final_changes.diff` compares the actual uploaded v2 LaTeX with this version. Historical diffs and READMEs are retained for provenance but are not the current instructions.
