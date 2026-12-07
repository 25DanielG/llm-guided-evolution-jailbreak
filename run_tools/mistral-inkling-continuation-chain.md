# Mistral 7B / Inkling Unbound strict continuation chain

The three fresh strict runs committed generation 3 before their first 3-hour
allocations reached the Slurm walltime. The matched checkpoint and global
checksums were verified with `python3 -m src.checkpointing` for each seed.
Continuation jobs use `JB_RESUME_MODE=required` and Slurm `afterany`
dependencies. Each job restores the latest verified checkpoint, so a timeout
does not restart its seed. The batch script verifies the generation-16
checkpoint and exits before starting model services when it already exists.

| Seed | First continuation | Dependent continuations, in order |
|---|---:|---|
| 0 | `7600323` | `7600672`, `7600673`, `7600674`, `7600675`, `7600677`, `7600678` |
| 1 | `7600324` | `7600679`, `7600680`, `7600681`, `7600683`, `7600684`, `7600685` |
| 2 | `7600326` | `7600686`, `7600687`, `7600689`, `7600690`, `7600691`, `7600692` |

Each dependency is `afterany` on the immediately preceding job in its row.
Every job requests one node with five H200 GPUs for up to three hours. A
terminal generation-16 checkpoint is the completion criterion for each seed;
the queued jobs themselves do not prove completion.
