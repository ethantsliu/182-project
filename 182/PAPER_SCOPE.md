# Paper reproduction scope

The optimizer-kernel report uses the root ANVIL2 trainer, `track_1_short/`, `182/optim-kernel/`, `182/results/`, `182/paper/`, and the relevant environment/job scripts in `182/tools/` and `182/gpu_session.sh`.

The reviewer flagged `182/fp8-attn-o`, `182/hadamard-fp8`, `182/lor`, `182/sparse24`, `182/structured`, and `182/experiments.d` as apparently unrelated to the report. They are outside the standalone paper archive. Their dependencies and historical purpose have not been audited across the entire repository, so they are retained in the training repository rather than deleted or moved. The paper regeneration instructions only require the report artifacts and the listed optimizer experiment sources. Review the flagged directories with the repository owner before archiving any code.
