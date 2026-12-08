# MLP / cuBLAS follow-up, 2026-12-08

One 8×H100 node. Trainer commit `39a5ce1`. PyTorch 2.10.0+cu128, Triton 3.6.0.

Seeds 14–17 are the measured block: each arm once in each position. Seed 99 is one warm-up per arm and is excluded from the means. Seeds 18–21 were not trained. The launcher had already queued them; those launches were refused before any training step. The `stdout/measured_s18_*.out` files are that refusal (`SEED_CUT`), not results.

`train_time_s` on the final `METRIC` line is the endpoint. Arm D (`skip_matrix`, `mlp_bank` only) is a timing measurement, not a valid training run.

| File | Contents |
|---|---|
| `runs.csv` | Every launch, including the refused seed-18 rows |
| `summary.txt` | Means for the 16 measured runs |
| `meta.txt` | Host, commit, software |
| `stdout/` | Process logs (`*.out`, not `*.log`) |
| `trainer/` | Per-run trainer output |

`182/paper/followup_runs.csv` is the measured summary used by the paper. `python3 182/paper/make_followup_fig.py` rebuilds the follow-up figure from that CSV.
