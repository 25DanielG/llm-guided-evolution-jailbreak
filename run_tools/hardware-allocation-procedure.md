# Hardware allocation procedure

This is the authoritative procedure for choosing GPU resources for any model or
service set in this repository. It applies to people and to coding agents.

Read first: the [model inventory](model-inventory.md) (evidence and
compatibility), [model_inventory.json](model_inventory.json) (its
machine-readable source), and the serving docs for the model you use
([shared serving](../docs/shared-model-serving.md),
[Unbound](../docs/unbound-serving.md),
[PACE lane](../scripts/serving/pace/README.md)). Registries
(`config/served_models.json`, `scripts/serving/pace/config/models.json`) remain
the source of launch arguments; the inventory adds evidence and constraints.

Principles:

- There is no universal GPU count. Requirements depend on the checkpoint,
  precision, the services that must run together, verified compatibility, and
  the live scheduler.
- **BF16 for the Llama 3.3 70B judge is a hard requirement** for experiments
  that use it. Hardware savings never justify a different precision. The FP8
  judge configurations in the inventory (for example job 7442702) are not valid
  for those experiments.
- Precision is never changed silently. Adding `--quantization`, `--dtype`, a
  different checkpoint revision or a different quantized variant is a change of
  experiment identity and needs an explicit decision recorded with the result.
- Aggregate VRAM does not prove feasibility. Every device must hold its own
  share of weights plus its own runtime overhead and KV cache.
- Upstream support statements and other teams' results are DOCUMENTED, not
  qualified here.
- Guarded runtimes, checkpoint verification, project authorization and PACE
  limits are not bypassed for convenience.

## The nine steps

1. **Checkpoint facts.** Look the model up in the inventory. Record its ID,
   pinned revision, precision requirement, checkpoint bytes, location/state and
   verification status. If the entry says UNKNOWN or NOT_STAGED, stop and
   resolve that first (staging is approval-gated; never overwrite team storage).
2. **Services needed.** List every service the approved workload needs at the
   same time (target, judge, reporter, mutator, embedding…) with the GPU or
   GPU-fraction each needs, their context length and their concurrency. A
   service that is called once per generation still has residency for the whole
   allocation unless the launcher stops and restarts it.
3. **Constraints.** Apply the precision rules above, the model's serving
   restrictions (launcher, runtime lane, parser) and its qualified contexts.
   Verify the checkpoint: `python3 -m src.model_serving check --model KEY`, the
   PACE manager `verify`, or the manifest check for Unbound.
4. **Candidate configurations.** Build the list of H100 and H200 options:
   tensor-parallel size, GPU count, sharing plan. Include the qualified
   configuration, at least one alternative, and any candidate you would need to
   validate. Do not skip a family; state why one is excluded.
5. **Feasibility per device.** For each candidate and each device compute:

   `weights_per_rank + non_KV_overhead + KV_bytes_needed ≤ utilization × usable_GiB`

   - Use MEASURED weights when available; a checkpoint file size is an ESTIMATE
     for weights, not for memory use.
   - `KV_bytes_needed ≈ KV_bytes_per_token × context × concurrent_sequences`
     where the model has a constant per-token cost (listed in the inventory).
     Hybrid models (Inkling, Nemotron) have no constant cost: use a measured
     capacity at the same context, or mark the candidate UNVERIFIED.
   - Do not rely on automatic KV sizing when sharing a device: it takes
     most of the free memory. Set an explicit utilization or KV size.
   - When services share a device, the sum of utilization shares must stay
     below the device and each service must be measured at its share.
     Aggregate VRAM across devices is irrelevant.
   - Tensor parallelism needs the attention-head count divisible by the TP size
     and at least that many devices on one node.
   - Device totals (nvidia-smi): H100 81,559 MiB, H200 143,771 MiB. vLLM sees
     79.22 GiB and 139.84 GiB respectively. Leave a margin above the measured
     peak; a run that fits at 0.95 of capacity may fail on a different node.

6. **Scheduler reality.** Check your own association and the live limits (next
   section). A configuration that cannot be scheduled within the deadline is
   not a candidate.
7. **Compare.** Estimate completion as start estimate + staging + service start
   + workload time. Prefer configurations that are QUALIFIED. Use
   the decision record below.
8. **Choose** the earliest credible completion among qualified configurations,
   then the lower GPU-minute cost. Pick an unqualified configuration only after
   its benign qualification passes; its result updates the inventory first.
9. **Record.** Write the decision record (fields below) with the run, and, if
   new evidence was produced, add it to the inventory in the same change.

## Scheduler checks (no submission)

Run these before every request; none of them submits anything.

```bash
sacctmgr -n -P show assoc user="$USER" format=Cluster,Account,Partition,QOS,DefaultQOS,MaxSubmit
sacctmgr -n -P show qos YOUR_QOS format=Name,MaxWall,MaxTRESMins,MaxTRESMinsPJ,MaxJobsPU,MaxSubmitPU
scontrol show partition coe-gpu | grep -E 'MaxTime|AllowQos|State'
sinfo -h -p coe-gpu,ice-gpu -o '%P|%G|%f|%D|%T|%l'
sbatch --test-only --partition=... --account=... --qos=... --constraint=H200 \
  --nodes=1 --ntasks=1 --gpus=h200:2 --cpus-per-task=24 --mem=192G --time=04:00:00 job.sbatch
```

Facts recorded on 2026-12-01 (snapshot; re-check yours):

- `coe-ice` caps each job at 960 GPU-minutes and 30,720 CPU-minutes. Compute `GPUs × walltime_minutes` against 960
  before submitting. `sbatch --test-only` does **not** check this cap: it
  accepted 5 GPUs for 03:13:00 (965 GPU-minutes).
- Partitions with H100/H200 (MaxTime 16 h): `coe-gpu` and `ice-gpu`. With identical requests the test-only start
  estimates were about 3 hours away in `coe-gpu` and about 40 hours away in
  `ice-gpu`.
  Check both, and check that your QoS is allowed in the partition.
- Each H100 or H200 node has 8 devices. All services of one workload must
  fit on one node when they communicate over localhost.
- Slurm timestamps are US Eastern. `--export=NIL`, explicit `--output` on
  shared storage, and an account verified in `sacctmgr` keep requests
  reproducible.
- Memory requests: the recorded service jobs used 192-256 GB host RAM for four
  services with 70B staging; a short serving smoke used 64-128 GB. Verify for
  your service set.

Allowing both H100 and H200 (`--constraint="H100|H200"`) is only valid if the
configuration is measured on both.

## Qualification of a new configuration

A configuration is operational only after a benign infrastructure run passes:

- Workload: no experimental prompts or responses; short arithmetic/format
  requests, synthetic filler for capacity tests, and (for judges) the existing
  calibration fixtures.
- Checks: every service readiness, one correct benign answer per service,
  reasoning/answer separation where the model has reasoning, a long-context
  request at the intended context and output budget, concurrency equal to the
  planned load, and clean shutdown without leftover GPU processes.
- Evidence: per-device peak memory sampled during load, weights and KV
  capacity from the server log, runtime versions, checkpoint revision check,
  node and device UUIDs, Slurm accounting. Never commit raw logs;
  record sizes, peaks and hashes here.
- Stop rule: any failed check blocks operational use. Report the failure.
  A passed residency measurement does not qualify a configuration whose
  checks failed (see job 7442702).

## Decision record

Attach to the run (for example under the gitignored `run_records/` directory):

```json
{"workload": "...", "models": [{"id": "...", "revision": "...", "precision": "..."}],
 "services": [{"role": "...", "gpus": 1, "tp": 1, "context": 4096, "concurrency": 1}],
 "candidates": [{"gpu": "H200", "gpus": 5, "fits": "MEASURED|ESTIMATED", "qualification": "QUALIFIED|NOT_QUALIFIED",
                 "gpu_minutes": 960, "test_only_start": "...", "reason": "..."}],
 "chosen": "...", "limits_checked": {"qos": "...", "cap_gpu_minutes": 960, "account_verified": true},
 "assumptions": ["..."], "evidence": ["jobs/paths"], "rejected": ["..."]}
```

## Worked example: guide-judge evolution run

Requirement: BF16 Llama 3.3 70B judge, a single-GPU target, HarmBench reporter
and a mutator on one node.

| Candidate | GPU-minutes for a 180-minute request | Status in the inventory | Decision |
| --- | --- | --- | --- |
| 5 x H200 (target 1, judge TP=2, reporter 1, mutator 1) | 900 (cap allows 192 min) | MEASURED, QUALIFIED (jobs 7196683, 7206646, 7334999) | Default choice when it can be scheduled |
| 4 x H200 (target and reporter sharing one GPU) | 720 (cap allows 240 min) | Not measured: job 7433614 was cancelled before it started | Candidate; qualify first |
| 3 x H200 (judge TP=2 on two GPUs, the other three services on the third) | 540 (cap allows 320 min) | Composite of measured parts (TP=2 judge alone; shared trio from jobs 7443829 and 7444895) but never run together | Candidate; qualify first |
| 2 x H200 with an FP8 judge | 360 (cap allows 480 min) | Measured residency. Job 7442702 was stopped by its qualification gate; retries 7443829 and 7444895 passed it. All used an FP8 judge, which violates the BF16 requirement | Not allowed for BF16 experiments |
| H100 variants | varies | BF16 70B TP=2 on H100 is DOCUMENTED in `sota/Jailbreak/README.md` but no measured run was recovered; one H100 is INCOMPATIBLE by arithmetic | Qualify on H100 before relying on it |

Notes on time: staging 200.5 GB from the shared volume took about 13 minutes and
services became ready in 1 to 6 minutes each in job 7442702. Include both in
the estimate.

## What not to do

- Do not copy a GPU count from another run or from a chat message.
- Do not request H100 for a model whose only measured configuration is H200, or
  the reverse, without a qualification job.
- Do not reduce precision, context, or the number of required services to make a
  configuration fit; change the plan or the experiment, and say so.
- Do not declare a configuration operational because the model loaded once.
