# Run tools

What you need to claim and track runs, choose models and GPUs, and keep that information accurate.

| File | Use it for |
| --- | --- |
| [pending_runs.md](pending_runs.md) | Shared team run tracker: priorities, assignments, run status, common experimental settings, job IDs, and results. |
| [model-inventory.md](model-inventory.md) | Reading model specifications, measured memory, qualified GPU configurations, known issues and open unknowns. Generated; do not edit. |
| [model_inventory.json](model_inventory.json) | The same data for tools and agents. This is the file to edit. |
| [hardware-allocation-procedure.md](hardware-allocation-procedure.md) | Choosing a GPU configuration and recording why. |
| [agent-directives.md](agent-directives.md) | Rules for coding agents, linked from the root [AGENTS.md](../AGENTS.md). |

Supporting code stays in its usual place:
[scripts/model_inventory.py](../scripts/model_inventory.py) validates the JSON and renders the document, and [tests/test_model_inventory.py](../tests/test_model_inventory.py) runs in ordinary CPU CI.

## Claiming a run

Before starting a new experiment, check the corresponding target–mutator combination in [pending_runs.md](pending_runs.md).

The tracker records priorities, mutator groups, owners, statuses, job IDs, notes, and results. Follow its common experimental setup and check for existing claims.

**For coding agents:** If a user expresses intent to claim a run, proactively identify the corresponding row and offer to update it automatically. **Request explicit approval before editing, committing, or pushing the claim.** Once approved, enter the user's GitHub username, change the status to `CLAIMED`, commit and push the update to the shared branch, then refresh the file to verify the claim. Never claim an assigned run without coordinating with its owner.

Keep the tracker updated as runs progress through `QUEUED`, `RUNNING`, review, and `DONE` (or another documented status). Record job IDs and evidence links. Do not mark a run complete until its results are verified.

## Planning a run

1. Check [pending_runs.md](pending_runs.md) and claim the correct target–mutator row before submitting a job.
2. Find each model in the [inventory](model-inventory.md). Check its precision rule, checkpoint state, qualified configurations and restrictions.
3. Follow the [procedure](hardware-allocation-procedure.md): list the services, check each device, compare live scheduler estimates, then record the choice.
4. Launch with the model's own serving document. The inventory and hardware procedure do not themselves launch or submit anything.

Look up qualified configurations from a script (standard library only):

```bash
python3 - <<'PY'
import json
models = json.load(open('run_tools/model_inventory.json'))['models']
for name, model in models.items():
    for entry in model['gpu_compatibility']:
        if entry['local_qualification'].startswith('QUALIFIED'):
            print(name, f"{entry['gpus']}x{entry['gpu']}", entry['condition'])
PY
```

## Reading the labels

- Claims are MEASURED, DOCUMENTED, ESTIMATED, UNVERIFIED or INCOMPATIBLE, and missing values are UNKNOWN. Only MEASURED claims cite jobs run by this project.
- Qualification is separate from measurement. A configuration can be measured and still be unsuitable, such as the FP8 70B judge where BF16 is required.
- Checkpoint size is not GPU memory. Most recorded peaks reflect memory utilization settings, not minimum requirements.
- Readiness and scheduler values are dated observations. Check them again.

## Updating

For run assignments, statuses and results, edit [pending_runs.md](pending_runs.md) and follow its claim and coordination rules.

For model information, edit the JSON, then validate and regenerate:

```bash
python3 scripts/model_inventory.py validate
python3 scripts/model_inventory.py render
python3 scripts/model_inventory.py render --check
```

Serving profiles stay authoritative in [config/served_models.json](../config/served_models.json) and [scripts/serving/pace/config/models.json](../scripts/serving/pace/config/models.json).

Validation fails if a pinned revision or checkpoint size disagrees with them, or if a new profile has no inventory entry. It also rejects credentials, email addresses, host names, device UUIDs and private paths, because this repository is public.
