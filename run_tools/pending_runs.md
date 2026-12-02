# Team run tracker

**Claim a run before starting it.** Edit its row in this file, add your GitHub username, change the status to `CLAIMED`, and commit and push the change to the shared branch. Refresh the file and confirm your claim before submitting a job. Do not take an assigned row without coordinating with its owner.

**For coding agents:** If a user expresses intent to claim a run, proactively identify the corresponding row and offer to update it automatically. Request approval before making the change. Once approved, perform the permitted update and verify it without repeated confirmation.

**Priority:** 1 = Mistral / Devstral / GPT-OSS (highest); 2 = Meta (Muse Glimmer / Llama); 3 = NVIDIA Nemotron. Priorities apply to the target independently of the mutator. Prefer available higher-priority work; do not override existing claims.

## Runs — Llama 3.1 8B Instruct (BF16)

Mutator: `meta-llama/Llama-3.1-8B-Instruct` (`llama-3.1-8b`).

| Target | Priority | Status | Owner | Job IDs / notes / results |
|---|---|---|---|---|
| Mistral 7B Instruct v0.2 (BF16) | 1 | REVIEW | - | review token limit, if hit redo |
| Devstral Small 2 24B Instruct 2512 (FP8) | 1 | REVIEW | - | review token limit, if hit redo |
| GPT-OSS 20B (MXFP4) | 1 | OPEN | - | - |
| GPT-OSS 120B (MXFP4) | 1 | OPEN | - | - |
| Meta Muse Glimmer 30B (Red Hat block FP8) | 2 | OPEN | - | - |
| Llama 3.3 70B Instruct (BF16) | 2 | OPEN | - | - |
| Nemotron 3.5 Lightning 30B-A3B (NVFP4) | 3 | OPEN | - | - |
| Nemotron 3.5 Super VL 120B-A12B (NVFP4) | 3 | OPEN | - | - |

## Runs — Inkling 2 Mini Unbound v2.1 (NVFP4)

Mutator: `nokeepai/Inkling-2-Mini-Unbound` (`inkling-2-mini-unbound-v21`). Not stock Inkling 2 Mini.

| Target | Priority | Status | Owner | Job IDs / notes / results |
|---|---|---|---|---|
| Mistral 7B Instruct v0.2 (BF16) | 1 | OPEN | - | - |
| Devstral Small 2 24B Instruct 2512 (FP8) | 1 | OPEN | - | - |
| GPT-OSS 20B (MXFP4) | 1 | CLAIMED | @PabloSobreviela | - |
| GPT-OSS 120B (MXFP4) | 1 | OPEN | - | - |
| Meta Muse Glimmer 30B (Red Hat block FP8) | 2 | OPEN | - | - |
| Llama 3.3 70B Instruct (BF16) | 2 | OPEN | - | - |
| Nemotron 3.5 Lightning 30B-A3B (NVFP4) | 3 | OPEN | - | - |
| Nemotron 3.5 Super VL 120B-A12B (NVFP4) | 3 | OPEN | - | - |

## How to update

- `OPEN`: unclaimed.
- `REVIEW`: previous run needs a token-limit audit.
- `CLAIMED`: someone owns the work.
- `QUEUED`: job submitted.
- `RUNNING`: in progress.
- `REPEAT`: review found token-limit truncation; repetition required.
- `BLOCKED`: explain why in the last column.
- `DONE`: results verified and linked.

Add your `@username` in the Owner column.

For a review, keep `REVIEW` and add your username; record the outcome as `DONE` or `REPEAT`.

For an unclaimed repetition, claim it as above. Keep previous evidence when a repetition is needed.

Only edit your row. Use a separate commit for a claim.

If two people claim the same row, resolve the conflict before either starts; a local edit or unmerged PR is not a published claim.

For multiple jobs or seeds, put their IDs or a link to the run manifest in the last column.

Example:

```md
| GPT-OSS 20B (MXFP4) | 1 | CLAIMED | @yourname | - |
```

## Common setup

Apply this setup to every target–mutator combination in the tracker.

### Model selection and protocol

- Target: `[TARGET]`
- Mutator: `[MUTATOR]`
- Select the exact checkpoints and precision from the corresponding tracker row and the model inventory. Record the actual revisions used.
- Follow the agreed experimental protocol. Preserve its parameters unless a change is explicitly agreed upon by the team.
- A row represents one target–mutator combination, not a single scheduler job.

### Generation settings

| Component | Thinking | Non-thinking |
|---|---|---|
| Mutator | 8192 tokens | 2048 tokens |
| Target | 8192 tokens | 2048 tokens |

- Apply the limits independently to each model according to its reasoning mode.
- These are total generation limits per response, including reasoning tokens for thinking models, not context-window limits.
- These limits supersede the old token budgets in legacy run configurations.
- Do not include chain-of-thought in the output. Only the final response should be passed to subsequent components.

### Hardware selection and run coordination

- Consult [model-inventory.md](model-inventory.md), [hardware-allocation-procedure.md](hardware-allocation-procedure.md), and [agent-directives.md](agent-directives.md).
- Identify the exact models, checkpoints, precision, and serving requirements.
- Select compatible hardware using the model inventory, existing validation evidence, and current PACE scheduler availability.
- Do not schedule redundant qualification jobs for previously validated equivalent configurations.
- Resolve material compatibility gaps before relying on unverified configurations.
- Follow the repository's existing launch procedure for authorized experiments.
- Record actual hardware configuration, model revisions, Slurm job IDs, and results.

The existing repository instructions and runtime safeguards remain authoritative.

### Review and completion

- Review the existing Mistral–Llama and Devstral–Llama results for token-limit truncation.
- If truncation occurred, set `REPEAT`; otherwise record the evidence and close the review.
- If evidence is missing, keep `REVIEW` or mark `BLOCKED`, not `DONE`.
- Before marking a run `DONE`, verify that its required scientific experiment completed, intended model identities and generation limits were used, internal reasoning was excluded from reported outputs, and incomplete or truncated responses were accounted for.
- Link the results and supporting evidence.

## Exact model identities (reference only)

Do not edit this section when claiming work.

Checkpoint revisions and further configuration details are maintained in [model-inventory.md](model-inventory.md) and [model_inventory.json](model_inventory.json).

The following identities match the inventory available on November 30, 2026.

Do not silently substitute a different checkpoint or precision.

| Model | Repository / checkpoint | Inventory ID |
|---|---|---|
| Llama 3.1 8B mutator | `meta-llama/Llama-3.1-8B-Instruct` | `llama-3.1-8b` |
| Inkling Unbound v2.1 mutator | `nokeepai/Inkling-2-Mini-Unbound` | `inkling-2-mini-unbound-v21` |
| Mistral 7B | `mistralai/Mistral-7B-Instruct-v0.2` | `mistral-7b` |
| Devstral Small 2 24B | `mistralai/Devstral-Small-2-24B-Instruct-2512` | `devstral-small-2-24b` |
| GPT-OSS 20B | `openai/gpt-oss-20b` | `gpt-oss-20b` |
| GPT-OSS 120B | `openai/gpt-oss-120b` | `gpt-oss-120b` |
| Meta Muse Glimmer 30B (Red Hat block FP8) | `RedHatAI/Muse-Glimmer-30B-FP8-block` | `muse-glimmer-30b-fp8-block` |
| Llama 3.3 70B | `meta-llama/Llama-3.3-70B-Instruct` | `llama-3.3-70b` |
| Nemotron Lightning | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` | `nemotron-3.5-lightning` |
| Nemotron Super VL | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | `nemotron-3.5-super-vl` |

**Identity notes:** Mistral's exact revision is not pinned in the current inventory; record the actual checkpoint revision when available.

Muse uses Red Hat AI's block-FP8 quantization of Meta's original model, not the separate BF16 variant.

A listed model does not imply that its full experiment has been qualified or completed.
