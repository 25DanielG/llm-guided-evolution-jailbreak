# Hardware allocation procedure

This is the authoritative procedure for choosing GPU resources for any model or service set in this repository. It applies to people and coding agents.

Read first: the [model inventory](model-inventory.md), [model_inventory.json](model_inventory.json), and the serving documentation for the model you use:

- [Shared serving](../docs/shared-model-serving.md)
- [Unbound](../docs/unbound-serving.md)
- [PACE lane](../scripts/serving/pace/README.md)

Registries (`config/served_models.json`, `scripts/serving/pace/config/models.json`) remain the source of launch arguments. The inventory adds evidence and constraints.

## Principles

- There is no universal GPU count. Requirements depend on the checkpoint, precision, services that must run together, existing compatibility evidence, and the live scheduler.
- **BF16 for the Llama 3.3 70B judge is a hard requirement** for experiments that use it. Hardware savings never justify a different precision.
- Never silently change model precision, quantization, revision, context, or required services.
- Aggregate VRAM does not prove feasibility. Every device must hold its own share of weights, runtime overhead, and KV cache.
- Reuse applicable hardware validation evidence. Do not repeat standalone qualification jobs for equivalent, previously validated configurations.
- Follow existing repository agent instructions and guarded launch procedures.

## Hardware selection procedure

### 1. Checkpoint facts

Look up the required models in the inventory.

Record their IDs, revisions, precision requirements, checkpoint sizes, locations, and verification status.

Resolve missing or unavailable checkpoints before relying on them.

### 2. Services needed

List every service required by the workload, including the target, judge, reporter, and mutator where applicable.

Record GPU placement, context length, concurrency, and whether services must remain resident simultaneously.

### 3. Constraints

Apply the required model precision, runtime compatibility, context limits, and serving restrictions.

Use the existing checkpoint-verification facilities.

### 4. Candidate configurations

Compare feasible H100 and H200 configurations.

Consider:

- GPU family and count
- Tensor-parallel size
- Per-device service placement
- Available GPU memory
- Previously measured configurations
- Current scheduler availability

Include at least one reasonable alternative when available.

### 5. Feasibility per device

For each candidate, verify:

`weights_per_rank + non_KV_overhead + KV_bytes_needed ≤ utilization × usable_GiB`

Use measured weights and KV requirements when available.

For models with approximately constant KV memory per token:

`KV_bytes_needed ≈ KV_bytes_per_token × context × concurrent_sequences`

For hybrid models such as Inkling or Nemotron, use applicable measurements or explicitly mark the estimate as unverified.

When several services share a device, account for their combined memory reservations.

Tensor parallelism must be compatible with the model architecture and the number of available devices.

Recorded device capacities:

| GPU | Device memory reported to vLLM |
|---|---|
| H100 | 79.22 GiB |
| H200 | 139.84 GiB |

Leave sufficient memory headroom.

### 6. Scheduler availability

Check the requesting user's current PACE association, partition, account, QoS, allocation limits, and estimated start time.

Use current scheduler information, not historical queue estimates.

### 7. Compare configurations

Estimate completion time as:

`estimated start + staging + service startup + workload runtime`

Prefer configurations supported by applicable validation evidence.

Where candidates have comparable expected completion times, consider reliability and GPU-minute consumption.

### 8. Choose hardware

Select the compatible allocation with the earliest credible completion time.

Do not schedule another standalone qualification job solely to repeat previously established compatibility.

Resolve material uncertainties for new configurations before relying on them.

### 9. Record and proceed

Record the decision and supporting evidence.

For authorized work, continue using the repository's existing launch procedure. A completed hardware decision is not itself experimental completion.

## Scheduler checks

Use the live scheduler before requesting resources.

```bash
sacctmgr -n -P show assoc user="$USER" format=Cluster,Account,Partition,QOS,DefaultQOS,MaxSubmit

sacctmgr -n -P show qos YOUR_QOS format=Name,MaxWall,MaxTRESMins,MaxTRESMinsPJ,MaxJobsPU,MaxSubmitPU

scontrol show partition coe-gpu | grep -E 'MaxTime|AllowQos|State'

sinfo -h -p coe-gpu,ice-gpu -o '%P|%G|%f|%D|%T|%l'
```

Use `sbatch --test-only` with the actual proposed resource configuration when checking schedulability.

### Recorded PACE information

The following observations were recorded on December 1, 2026. Recheck current limits.

- `coe-ice`: 960 GPU-minutes per job
- `coe-ice`: 30,720 CPU-minutes per job
- H100/H200 nodes: 8 GPUs per node
- Applicable partitions include `coe-gpu` and `ice-gpu`
- Recorded maximum partition wall time: 16 hours

Calculate:

`GPU-minutes = requested GPUs × requested wall-time minutes`

`sbatch --test-only` does not independently enforce every resource limit.

Services communicating over localhost must fit within the selected node arrangement.

Do not assume H100 and H200 configurations are interchangeable without appropriate compatibility evidence.

## Reusing validation evidence

Previously validated configurations do not require repeated standalone infrastructure qualification when their evidence applies to the selected models, precision, runtime, hardware placement, and context requirements.

For materially changed or unverified configurations, resolve compatibility uncertainties before production use.

The existing repository safeguards remain authoritative. This procedure does not introduce additional authorization stages or duplicate their implementation.

## Decision record

Attach a concise decision record to the run, for example under the gitignored `run_records/` directory.

```json
{
  "workload": "...",
  "models": [
    {
      "id": "...",
      "revision": "...",
      "precision": "..."
    }
  ],
  "services": [
    {
      "role": "...",
      "gpus": 1,
      "tp": 1,
      "context": 4096,
      "concurrency": 1
    }
  ],
  "candidates": [
    {
      "gpu": "H200",
      "gpus": 3,
      "fits": "MEASURED|ESTIMATED|UNVERIFIED",
      "gpu_minutes": 900,
      "test_only_start": "...",
      "reason": "..."
    }
  ],
  "chosen": "...",
  "limits_checked": {
    "qos": "...",
    "cap_gpu_minutes": 960,
    "account_verified": true
  },
  "assumptions": [],
  "evidence": [],
  "rejected": []
}
```

The illustrative values above are not an allocation recommendation.

## Worked example: guide-judge evaluation

Requirement: BF16 Llama 3.3 70B judge, a target, HarmBench reporter, and mutator on one node.

| Candidate | GPU-minutes for 180 minutes | Evidence |
|---|---:|---|
| 5 × H200 | 900 | Previously measured and qualified configurations |
| 4 × H200 | 720 | Shared-service configuration not fully measured |
| 3 × H200 | 540 | Composite of measurements; combined compatibility must be checked |
| 2 × H200 with FP8 judge | 360 | Incompatible with BF16 judge requirement |
| H100 variants | Varies | Requires appropriate H100 compatibility evidence |

The 5 × H200 configuration has historical validation evidence, but current scheduling and workload requirements determine the final choice.

Staging and startup times must be included in completion estimates.

## What not to do

- Do not copy GPU counts blindly from previous experiments.
- Do not change precision, context, or required services solely to fit a smaller allocation.
- Do not assume a model fits because aggregate VRAM is sufficient.
- Do not repeat standalone qualification jobs when equivalent validation evidence already applies.
- Do not treat unverified compatibility as established.
- Do not claim that a preliminary infrastructure test completed the scientific experiment.
