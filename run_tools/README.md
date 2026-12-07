# Run tools

Resolve the scientific protocol, claim and track runs, and choose compatible models and GPUs.

| File | Use it for |
| --- | --- |
| [pending_runs.md](pending_runs.md) | Shared tracker for assignments, protocol references, job IDs, and results. |
| [finished runs](finished%20runs/) | Verified completion records with results and evidence for runs marked `DONE`. |
| [scientific-protocol.md](scientific-protocol.md) | Protocol authority, required run records, historical evidence, and decisions awaiting team confirmation. |
| [model-inventory.md](model-inventory.md) | Reading model specifications, measured memory, qualified GPU configurations, known issues and open unknowns. Generated; do not edit. |
| [model_inventory.json](model_inventory.json) | The same data for tools and agents. This is the file to edit. |
| [hardware-allocation-procedure.md](hardware-allocation-procedure.md) | Choosing a GPU configuration and recording why. |
| [agent-directives.md](agent-directives.md) | Rules for coding agents, linked from the root [AGENTS.md](../AGENTS.md). |

Supporting code stays in its usual place:
[scripts/model_inventory.py](../scripts/model_inventory.py) validates the JSON and renders the document, and [tests/test_model_inventory.py](../tests/test_model_inventory.py) runs in ordinary CPU CI.

## Claiming a run

Before starting a new experiment, check the corresponding target–mutator combination in [pending_runs.md](pending_runs.md).

Check existing claims and identify the protocol reference for the proposed run. A claim coordinates ownership. The protocol reference identifies the scientific design.

**For coding agents:** If a user expresses intent to claim a run, proactively identify the corresponding row and offer to update it automatically. **Request explicit approval before editing, committing, or pushing the claim.** Once approved, enter the user's GitHub username, change the status to `CLAIMED`, commit and push the update to the shared branch, then refresh the file to verify the claim. Never claim an assigned run without coordinating with its owner.

Keep the tracker updated as runs progress through `QUEUED`, `RUNNING`, review, and `DONE` (or another documented status). Record job IDs and evidence links. Do not mark a run complete until its results are verified.

## Planning a run

1. Identify the target–mutator row in [pending_runs.md](pending_runs.md) and resolve its [scientific protocol](scientific-protocol.md). Verify the effective selector, objectives, and other scientific settings against that record.
2. Find each model in the [inventory](model-inventory.md). Check its precision rule, checkpoint state, qualified configurations and restrictions.
3. Use the [hardware procedure](hardware-allocation-procedure.md) to check each service and device, compare live estimates, and record the allocation.
4. Claim the correct row before submission and use the existing guarded launcher for the selected protocol and serving profiles.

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
