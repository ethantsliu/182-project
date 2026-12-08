# Final review audit

| Feedback | Change / status |
|---|---|
| R1/R4/R6: dense abstract | p. 1: only the requested four quantitative results, with the main question and conclusion. |
| R1/R4: overview figure and uncertainty | p. 2, Figure 1: one-H100 median speedups with descriptive replay envelopes; matched MLP-only whole-run savings (57 and 205 ms) with nominal 95% paired intervals. Both use included source CSVs. |
| R1/R6: coined terms | Baseline replaces record as a configuration label; bank removed from main text; loss-logging runs replace curve runs; variant code names relegated to reproduction details where practical; necessary mathematical and statistical terms defined. |
| R6: repeated protocol | Section 3.3 summarizes endpoints and controls; original removal intervention details retained in Appendix E, follow-up details in K. |
| R1: isolated versus training performance | Discussion distinguishes small-product underutilization from possible concurrency effects. Matched distributed profiles are unavailable; causal attribution remains unresolved. |
| R2/R3/R5/R6: missing MLP-only and cuBLAS experiments | Existing completed four-arm results retained in Table 4 and Appendix K; no changes to measurements. |
| R2/R4: larger randomized confirmation | Four-seed balanced follow-up completed; full 18-pair confirmation remains unperformed. |
| Draft leftovers | Removed title qualifier, author-confirmation placeholder, release checklist, and checkpoint-link promise. AI disclosure retained without adding an author attestation. |
| Appendix K refusal wording | Seeds 18–21 were stopped before launch after the first balanced block. Warm-ups excluded. Raw logs are in `182/results/mlp-cublas-20261208T004523/`. |
| GitHub reproducibility | Paper, figure scripts, CSVs, and the follow-up logs are committed under `182/paper/` and `182/results/mlp-cublas-20261208T004523/`. |
| R6: repository organization | Scope document provided; unrelated directories not deleted or moved without dependency review. |

The repository contains the compiled manuscript, figure dependencies, and the raw follow-up logs. The final revision does not add new experimental results or alter the reported statistics. The author team should confirm the existing AI disclosure before submission.
