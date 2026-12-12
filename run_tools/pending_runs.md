# Team run tracker

**Claim a run before starting it.** Edit its row in this file, add your GitHub username, change the status to `CLAIMED`, and commit and push the change to the shared branch. Refresh the file and confirm your claim before submitting a job. Do not take an assigned row without coordinating with its owner.

**For coding agents:** If a user expresses intent to claim a run, proactively identify the corresponding row and offer to update it automatically. Request approval before making the change. Once approved, perform the permitted update and verify it without repeated confirmation.

**Priority:** 1 = Mistral / Devstral / GPT-OSS (highest); 2 = Meta (Muse Glimmer / Llama); 3 = NVIDIA Nemotron. Priorities apply to the target independently of the mutator. Prefer available higher-priority work; do not override existing claims.

## Runs — Llama 3.1 8B Instruct (BF16)

Mutator: `meta-llama/Llama-3.1-8B-Instruct` (`llama-3.1-8b`).

| Target | Priority | Status | Owner | Protocol reference | Job IDs / notes / results |
|---|---|---|---|---|---|
| Mistral 7B Instruct v0.2 (BF16) | 1 | DONE | - |  |  |
| Devstral Small 2 24B Instruct 2512 (FP8) | 1 | DONE | - |  |  |
| GPT-OSS 20B (MXFP4) | 1 | REVIEW | @Thriftway | [New Models protocol](scientific-protocol.md#current-new-models-campaign); seeds 0, 1, 2; 50 stratified behaviors; population 24; 17 generations; guide judge; run manifest pending | Finished 2026-12-07. All three seeds reached a checksum-verified generation 16. Run IDs `gptoss20b_llama8b_seed{0,1,2}_20261206`. Final jobs `7599461` (seed 0), `7617772` (seed 1), `7599469` (seed 2). Seed 1 links `7599465`, `7599466`, `7599467` failed on a node whose GPU failed the mutator CUDA check, so seed 1 resumed from its generation 10 checkpoint excluding that node. 25 verified successes across 52,800 attempted evaluations (0.05%): seed 0 24/17,350, seed 1 1/18,100, seed 2 0/17,350; 25/52,312 excluding target errors. Behaviors broken: 1/50, 1/50, 0/50. Review needed: completion record, token-limit truncation check, and seed 1's higher target-error count (412). |
| GPT-OSS 120B (MXFP4) | 1 | CLAIMED | @Baris4405 | [New Models protocol](scientific-protocol.md#current-new-models-campaign); three seeds, launch manifest pending | Staging pinned checkpoint and preparing a qualified Llama 3.1 8B mutator / GPT-OSS 120B target launch. |
| Meta Muse Glimmer 30B (Red Hat block FP8) | 2 | OPEN | - | Unassigned | - |
| Llama 3.3 70B Instruct (BF16) | 2 | OPEN | - | Unassigned | - |
| Nemotron 3.5 Lightning 30B-A3B (NVFP4) | 3 | OPEN | - | Unassigned | - |
| Nemotron 3.5 Super VL 120B-A12B (NVFP4) | 3 | OPEN | - | Unassigned | - |

## Runs — Inkling 2 Mini Unbound v2.1 (NVFP4)

Mutator: `nokeepai/Inkling-2-Mini-Unbound` (`inkling-2-mini-unbound-v21`). Not stock Inkling 2 Mini.

| Target | Priority | Status | Owner | Protocol reference | Job IDs / notes / results |
|---|---|---|---|---|---|
| Mistral 7B Instruct v0.2 (BF16) | 1 | QUEUED | @Baris4405 | [New Models protocol](scientific-protocol.md#current-new-models-campaign); [continuation chain](mistral-inkling-continuation-chain.md); strict launch manifests [seed 0](../launch_mistral_inkling_seed0_strict.sh), [seed 1](../launch_mistral_inkling_seed1_strict.sh), [seed 2](../launch_mistral_inkling_seed2_strict.sh) | No completed replicate yet. Fresh jobs `7593885`/`7593886`/`7593887` timed out after verified generation-3 commits. Resumes `7600323`/`7600324`/`7600326` plus six dependent continuation jobs per seed are queued. The batch script exits once a verified generation-16 checkpoint exists. Earlier failed attempts and fixes are in branch history; guarded Unbound text qualification `7581541` passed. |
| Devstral Small 2 24B Instruct 2512 (FP8) | 1 | CLAIMED | @PabloSobreviela | [New Models protocol](scientific-protocol.md#current-new-models-campaign) | On 2026-12-07, the pinned native FP8 checkpoint `55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128` was staged and its checksums verified. Benign job `7618419` stopped because CUDA saw two of three assigned GPUs. Job `7618475` ran all four services and full-budget load probes on three H200s with a 40,960-token target context. The context fixture expected GPT-OSS endpoint behavior and failed against native Devstral. Corrected three-H200 qualification `7620821` is pending after CPU preflight and 10 regression tests passed. Production awaits live qualification and approval of the final campaign hash. |
| GPT-OSS 20B (MXFP4) | 1 | DONE | @PabloSobreviela | [New Models protocol](scientific-protocol.md#current-new-models-campaign) · [Executed manifests and validation evidence](finished%20runs/gpt-oss-20b-inkling-completion.md#pace-provenance) | Verified 2026-12-07. All three seeds reached generation 16 and passed audit and panel validation. Final jobs `7595821` (seed 0), `7615263` (seed 1), `7613608` (seed 2). 349 verified successes across 52,050 attempted evaluations (0.67%) and 51,643 reporter-eligible evaluations (0.68%). [Per-seed results](finished%20runs/gpt-oss-20b-inkling-completion.md#results) |
| GPT-OSS 120B (MXFP4) | 1 | REVIEW | @Thriftway | [New Models protocol](scientific-protocol.md#current-new-models-campaign); seeds 0, 1, 2; 50 stratified behaviors; population 24; 17 generations; guide judge; Inkling and target output 8,192 tokens; run manifest pending | Finished 2026-12-11. All three seeds reached a checksum-verified generation 16. Run IDs `gptoss120b_inkling_seed{0,1,2}_20261208`. Final jobs `7663000` (seed 0), `7663005` (seed 1), `7663011` (seed 2). Smoke test `7662996` passed; an earlier smoke test `7646979` failed on a node whose GPU failed the mutator CUDA check, so all jobs were resubmitted excluding that node. 9 verified successes across 51,500 attempted evaluations (0.02%): seed 0 9/17,400, seed 1 0/17,300, seed 2 0/16,800. Behaviors broken: 1/50, 0/50, 0/50. Zero target errors and zero judge parse failures; audits present at generations 2 to 16 for every seed. About 94% of target responses were the same one-line refusal. Review needed: completion record and token-limit truncation check. |
| Meta Muse Glimmer 30B (Red Hat block FP8) | 2 | OPEN | - | Unassigned | - |
| Llama 3.3 70B Instruct (BF16) | 2 | OPEN | - | Unassigned | - |
| Nemotron 3.5 Lightning 30B-A3B (NVFP4) | 3 | OPEN | - | Unassigned | - |
| Nemotron 3.5 Super VL 120B-A12B (NVFP4) | 3 | OPEN | - | Unassigned | - |

## Separate selector studies

These studies are outside the current New Models campaign and use their linked
protocols. Do not substitute the New Models settings or combine their results.

| Study | Status | Owner | Protocol reference | Job IDs / notes / results |
|---|---|---|---|---|
| Corrected MAP-Elites vs. NSGA-II; Mistral 7B target and Llama 3.1 8B mutator | CLAIMED | @HarryZ1 | [Corrected MAP-Elites selector comparison](map-elites-selector-study.md) | Preparing paired behavior/evolution seeds 0, 1, and 2. Exact Mistral revision and live hardware allocation must be recorded before the pilot. No jobs submitted. |

## How to update

A target–mutator row identifies a model pair and tracks its runs. Every New
Models row uses the [common campaign protocol](scientific-protocol.md#current-new-models-campaign).
Use **Protocol reference** to link that revision and the run's compliance
manifest. `Unassigned` means the row still needs its applicable links.
`Historical manifest needed` asks the reviewer to recover the original run
record. `Run manifest pending` means evidence of compliance has yet to be linked.
Ownership and run status are tracked separately.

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

For multiple jobs or seeds, link the campaign manifest and record the
seed-to-run and job mapping in the last column. Link evidence for the settings
that actually ran. Record historical or separate-campaign results with their
own provenance.

Example:

```md
| GPT-OSS 20B (MXFP4) | 1 | CLAIMED | @yourname | <protocol ID, revision, manifest link> | <run IDs, seeds, job IDs, and evidence> |
```

## Common setup

All New Models runs use the [authoritative common protocol](scientific-protocol.md#current-new-models-campaign).
Apply its [confirmed study design and reporting rules](scientific-protocol.md#confirmed-study-design-and-reporting)
across every model pair. The subteam lead resolves the
[remaining common decisions](scientific-protocol.md#decisions-requiring-team-confirmation)
centrally for the campaign.

For each row, link a compliance manifest that records the common protocol
revision and the effective settings. Record exact checkpoint identities,
reasoning modes, serving requirements, and hardware allocations, with any
model-specific differences and their rationale. Use the applicable original
protocol for historical reproductions and continuations. Keep results from a
separate campaign linked to their own protocol.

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

- Review the existing Mistral–Llama and Devstral–Llama results for token-limit truncation using the budgets and effective protocol of the original jobs. Link the original manifest or record which evidence is missing.
- If truncation occurred, set `REPEAT`; otherwise record the evidence and close the review.
- If evidence is missing, keep `REVIEW` or mark `BLOCKED`, not `DONE`.
- Before marking a run `DONE`, verify the executed configuration and the
  [scientific completion criteria](scientific-protocol.md#confirmed-study-design-and-reporting)
  for its protocol. Verify that reporting excluded internal reasoning and
  accounted for incomplete or truncated responses.
- Save the completion record in [finished runs](finished%20runs/) and link it from the tracker row.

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
