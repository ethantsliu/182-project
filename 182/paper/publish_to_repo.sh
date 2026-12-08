#!/usr/bin/env bash
# Run locally with a checked-out training repository. Stages files; never commits or pushes.
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "${1:?usage: publish_to_repo.sh /path/to/182-project [actual-followup-log-directory]}" && pwd)
repo=$(git -C "$repo" rev-parse --show-toplevel)
[[ -f "$repo/train_gpt.py" && -d "$repo/182/paper" ]] || { echo 'Not the expected 182-project checkout.' >&2; exit 1; }
[[ -z $(git -C "$repo" status --porcelain) ]] || { echo 'Checkout must be clean; commit or stash local work first.' >&2; exit 1; }
logdest="$repo/182/results/mlp-cublas-20261208T004523"
logsrc=${2:-$logdest}
[[ -d "$logsrc" ]] && [[ -f "$logsrc/runs.csv" ]] && [[ -n $(find "$logsrc/stdout" -type f -name '*.out' -print -quit) ]] || { echo 'Original follow-up logs are required (runs.csv and stdout/*.out); supply the real log directory.' >&2; exit 1; }
logsrc=$(cd -- "$logsrc" && pwd)
if [[ "$logsrc" != "$logdest" && -e "$logdest" ]]; then echo 'Log destination already exists; reconcile manually.' >&2; exit 1; fi
files=(main.tex main.pdf nips15submit_e.sty fig_bench.png fig_maps.png fig_profile.png fig_profile_late.png fig_overview.png fig_overview.pdf fig_curve.png fig_curve.pdf fig_sweep.png fig_sweep.pdf fig_paired_review.png fig_paired_review.pdf fig_followup.png fig_followup.pdf make_review_figs.py make_followup_fig.py overview_bench_input.csv paired_input.csv curve_input.csv sweep_input.csv followup_runs.csv paired_stats.txt followup_stats.txt run_followups_4seed.sh README.md REVIEW_AUDIT.md final_changes.diff)
for f in "${files[@]}"; do [[ -f "$src/$f" ]] || { echo "Missing $f" >&2; exit 1; }; done
if [[ "$logsrc" != "$logdest" ]]; then mkdir -p "$logdest"; cp -a "$logsrc/." "$logdest/"; fi
# Preserve the upstream README; add this archive's instructions separately.
for f in "${files[@]}"; do
  dest=$f; [[ $f != README.md ]] || dest=FINAL_REPRODUCIBILITY.md
  cp -- "$src/$f" "$repo/182/paper/$dest"
  git -C "$repo" add -f -- "182/paper/$dest"
done
cp -- "$src/PAPER_SCOPE.md" "$repo/182/PAPER_SCOPE.md"
git -C "$repo" add -- 182/PAPER_SCOPE.md
git -C "$repo" add -f -- 182/results/mlp-cublas-20261208T004523
printf '\nFiles staged. Review staged changes, then commit and push your branch.\n'
git -C "$repo" diff --cached --stat
