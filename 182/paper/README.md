# Report

`main.tex` is the report and `main.pdf` the built copy. The report uses the NeurIPS 2015 style (`nips15submit_e.sty`, from https://neurips.cc/Conferences/2015/PaperInformation/StyleFiles). `overleaf.zip` holds `main.tex`, the style file and the figures: in Overleaf choose New Project, Upload Project, and select the zip.

## Reproducing the figures and tables

```bash
bash 182/paper/reproduce.sh
```

This needs no GPU (Python with NumPy, Matplotlib and SciPy; `latexmk` for the PDF). It rebuilds `182/results/tables.md` from the logs in `182/results/raw/`, draws the appendix figures with `make_figs.py`, then redraws the revised figures with `make_review_figs.py` and `make_followup_fig.py` from the CSVs in this folder, and builds `main.pdf`. The two revised-figure scripts also run on their own from this folder (as in Appendix B of the report). The numbers in the LaTeX tables are typed from `tables.md`, the CSVs and the `METRIC` lines of the logs.

| In the report | Made by | From |
|---|---|---|
| Figure 1 (`fig_overview`) | `make_review_figs.py` | `overview_bench_input.csv` (`raw/bringup-1119/bench.log`; maps row from `raw/flowmatic-compile-1124/compile_bench.log`), `followup_runs.csv` |
| Figure 2 (the two evaluation orders) | drawn in `main.tex` | no data |
| Figure 3 (`fig_sweep`) | `make_review_figs.py` | `sweep_input.csv` (`raw/jobs/qlabs-13354/sweep.log`; `tables.md` C2) |
| Figure 4 (`fig_paired_review`) | `make_review_figs.py` (statistics in `paired_stats.txt`) | `paired_input.csv` (`182/results/runs.csv`) |
| Figure 5 (`fig_curve`) | `make_review_figs.py` | `curve_input.csv` (`tables.md` B2c, curve runs) |
| Figure 6 (`fig_maps`) | `make_figs.py` | the six map coefficients (no data) |
| Figure 7 (`fig_bench`) | `make_figs.py` | `raw/bringup-1119/bench.log` (`tables.md` C) |
| Figure 8 (`fig_profile`) | `make_figs.py` | `raw/jobs/fastest-1-*/out/session/profile/root/analysis.txt` (`tables.md` D) |
| Figure 9 (`fig_profile_late`) | `make_figs.py` | `raw/jobs/qlabs-13354/profile-late/analysis.txt` (`tables.md` D2) |
| Figure 10 (`fig_followup`) | `make_followup_fig.py` (statistics in `followup_stats.txt`) | `followup_runs.csv` (`182/results/mlp-cublas-20261208T004523/`) |
| Tables 1 and 5 (settings, map coefficients) | read from the code | `train_gpt.py`, `track_1_short/` |
| Table 2 (MLP group benchmark) | `tables.md` C | `raw/bringup-1119/bench.log`; compiled-baseline row from `raw/flowmatic-compile-1124/compile_bench.log` |
| Table 3 (savings against the baseline) | `tables.md` B2c (all sessions, 10 common seeds) and C | the timing logs of all three sessions |
| Tables 4 and 10 (four-arm follow-up) | `make_followup_fig.py` | `followup_runs.csv` |
| Table 6 (error by maps per restart) | `python 182/optim-kernel/restart_interval.py` (CPU; output in `182/optim-kernel/restart_interval.md`) | synthetic matrices |
| Table 7 (step time by stage) | `tables.md` B4 (upper rows) and B2c (paired savings) | the timing logs |
| Table 8 (session 3, unpaired) | `tables.md` B2c | `raw/jobs/qlabs-13354/root-time-*.log` |
| Table 9 (with and without `torch.compile`) | `182/optim-kernel/compile_bench.py` | `raw/flowmatic-compile-1124/compile_bench.log` |

`fig_paired.png` and `fig_steploop.png` are from earlier drafts and are not in the report. `182/results/README.md` says where each logged number comes from.

## Rerunning the experiments

These need one 8xH100 node. From the repository root, after `bash 182/tools/node_setup.sh`:

```bash
python 182/optim-kernel/bench.py --json kbench.json                       # kernel microbenchmark (one GPU)
python -m pytest 182/optim-kernel/test_optim_kernel.py -q                 # kernel tests
RUN_METRICS=1 TRAIN_SEED=1 torchrun --standalone --nproc_per_node=8 train_gpt.py                          # record
RUN_METRICS=1 TRAIN_SEED=1 ANVIL_KERNEL=gram222s torchrun --standalone --nproc_per_node=8 train_gpt.py    # Gram-space kernel
RUN_METRICS=1 TRAIN_SEED=1 ANVIL_ABLATE=skip_matrix torchrun --standalone --nproc_per_node=8 train_gpt.py # ablation
```

Add `VAL_CURVE=150` for validation curves, `TRAIN_LOSS_EVERY=25` for training loss and `SAVE_CHECKPOINT=1` to save the final model. With no flag set the trainer is the record.

## Model checkpoints

Final models (step 1194, seed 5) of the record and of the Gram-space update, with their training logs, are in the release [`checkpoints-seed5`](https://github.com/ethantsliu/182-project/releases/tag/checkpoints-seed5) (941 MB each; too large for git). Each file is a `torch.save` dict with `step`, `code`, `model` and `optimizer`.

| File | Command | Validation loss | SHA-256 |
|---|---|---|---|
| [`anvil2-base-seed5.pt`](https://github.com/ethantsliu/182-project/releases/download/checkpoints-seed5/anvil2-base-seed5.pt) | `TRAIN_SEED=5 SAVE_CHECKPOINT=1` | 3.2737 | `ccd3efee…5c99` |
| [`anvil2-gram222s-seed5.pt`](https://github.com/ethantsliu/182-project/releases/download/checkpoints-seed5/anvil2-gram222s-seed5.pt) | `TRAIN_SEED=5 SAVE_CHECKPOINT=1 ANVIL_KERNEL=gram222s` | 3.2737 | `49a9ca4d…0a44` |

The full checksums are in the release notes.
