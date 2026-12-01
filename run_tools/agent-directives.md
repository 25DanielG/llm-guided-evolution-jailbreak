# Agent directives

These rules apply repository-wide to any change that touches model integration,
inference or a Slurm submission.

## Read first

1. [Model inventory](model-inventory.md) and [model_inventory.json](model_inventory.json)
2. [Hardware allocation procedure](hardware-allocation-procedure.md)
3. The serving document for the model:
   [docs/shared-model-serving.md](../docs/shared-model-serving.md),
   [docs/unbound-serving.md](../docs/unbound-serving.md),
   [scripts/serving/pace/README.md](../scripts/serving/pace/README.md),
   [docs/overnight-operations.md](../docs/overnight-operations.md) or
   [sota/Jailbreak/README.md](../sota/Jailbreak/README.md)

## Rules

- Choose hardware with the procedure, per model and workload. There is no fixed
  GPU count in this repository; counts copied from old jobs are not a decision.
- You may choose freely among configurations the inventory marks as qualified.
  Anything else needs the benign qualification in the procedure first.
- Never change model precision, quantization, revision or context silently. The
  Llama 3.3 70B judge must stay BF16 in experiments that require it, and that
  outranks hardware savings. FP8 judge results are not BF16 evidence.
- Do not bypass guarded launchers, checkpoint verification, project
  authorization or PACE limits.
- Before submitting, verify your own Slurm association and the live partition
  and QoS limits, and check `GPUs × minutes` against the per-job cap yourself.
  `sbatch --test-only` does not check it. Record the alternatives considered.
- Mark missing facts UNKNOWN or UNVERIFIED and estimates ESTIMATED with a
  method. Do not turn an estimate into a claim.
- This repository is public. Never commit raw logs, prompts, responses,
  credentials, personal identifiers, host names or private paths.

## Updating the inventory

Edit `run_tools/model_inventory.json` only, citing the job ID and the evidence
file's name and SHA-256. Then run:

```bash
python3 scripts/model_inventory.py validate
python3 scripts/model_inventory.py render
python3 -m pytest tests/test_model_inventory.py
```
