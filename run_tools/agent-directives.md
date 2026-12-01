# Agent directives

These rules apply repository-wide to any change that touches model integration, inference, or a Slurm submission.

## Read first

1. [Model inventory](model-inventory.md) and [model_inventory.json](model_inventory.json)
2. [Hardware allocation procedure](hardware-allocation-procedure.md)
3. The serving document for the model:
   - [docs/shared-model-serving.md](../docs/shared-model-serving.md)
   - [docs/unbound-serving.md](../docs/unbound-serving.md)
   - [scripts/serving/pace/README.md](../scripts/serving/pace/README.md)
   - [docs/overnight-operations.md](../docs/overnight-operations.md)
   - [sota/Jailbreak/README.md](../sota/Jailbreak/README.md)

## Rules

- Choose hardware using the model inventory and hardware allocation procedure. There is no fixed GPU count for every experiment.
- Reuse applicable validation evidence rather than repeating standalone infrastructure qualification jobs for equivalent configurations.
- Resolve material compatibility gaps before relying on new configurations.
- Never silently change model precision, quantization, revision, or context. The Llama 3.3 70B judge must remain BF16 in experiments requiring it.
- Once the user explicitly approves a specified task, proceed with its permitted routine steps without redundant confirmation.
- Follow the repository's existing guarded launch, authorization, checkpoint-verification, and resource controls.
- Verify Slurm association, live partition and QoS limits, and GPU-minute consumption before submission.
- Mark missing facts UNKNOWN or UNVERIFIED and estimates ESTIMATED. Do not present estimates as measurements.
- Do not report preliminary infrastructure checks as completed scientific experiments.
- This repository is public. Never commit raw logs, prompts, responses, credentials, personal identifiers, hostnames, or private paths.

## Updating the inventory

Edit `run_tools/model_inventory.json` only, citing the job ID and the evidence file's name and SHA-256.

Then run:

```bash
python3 scripts/model_inventory.py validate
python3 scripts/model_inventory.py render
python3 -m pytest tests/test_model_inventory.py
```
