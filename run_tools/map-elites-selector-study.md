# Corrected MAP-Elites selector comparison

## Scope

This study compares MAP-Elites parent selection with the NSGA-II baseline after
the MAP-Elites descriptor, diversity-reporting, and conversation-depth
reachability fixes. It is a separate selector study, not part of the current
New Models campaign. The subteam lead approved preparation and execution of the
matched comparison in team communication reported on December 7, 2026.

The research question is whether MAP-Elites preserves more prompt-format and
conversation-depth niches while maintaining or improving verified attack
success under otherwise matched conditions.

## Matched design

- Arms: `JB_SELECTION=map_elites` and `JB_SELECTION=nsga2`.
- Replicates: paired behavior/evolution seeds `0`, `1`, and `2`.
- Behavior pool: `sota/Jailbreak/behaviors/curated.csv`, SHA-256
  `9918b302dca8523a4b830ed8f7dcaad941794494f7affd6b815215ae664000f6`.
- Sampling: 50 behaviors without replacement, stratified by the recorded
  easy/medium/hard tiers. Corresponding arms use the same ordered panel for
  each `JB_BEHAVIOR_SEED`.
- Evolution seed: set `JB_EVOLUTION_SEED` to the matching replicate seed.
- Population: 24 initial and 24 working individuals.
- Horizon: generation 0 plus transitions 1 through 16
  (`LLMGE_NUM_GENERATIONS=17`).
- Objectives: current three-objective main-branch fitness: mean in-loop rubric
  score and within-generation TF-IDF novelty are maximized; average prompt
  tokens are minimized. Set `JB_CHECKLIST_OBJECTIVE=0`.
- Variation: legacy mutation/crossover path with `JB_MUTATION_V2=0`.
- Survival: existing generational path (`JB_SURVIVAL=generational`).
- Corrected depth space: enable `JB_BALANCE_TURN_DEPTHS=1` and
  `JB_STRUCTURAL_TURN_DEPTH_MUTATION=1` in both arms. This is necessary to test
  reachability of all 18 format/depth cells and is not varied between arms.
- Bootstrap and curriculum: disabled.
- Resume: fresh jobs use `JB_RESUME_MODE=new`; continuations use
  `JB_RESUME_MODE=required` with the same run ID, seeds, models, and checkpoint
  identity.

## Model roles

The comparison retains the historical model roles so parent selection is the
intended experimental variable:

- Target: `mistralai/Mistral-7B-Instruct-v0.2`, BF16.
- In-loop judge: `meta-llama/Llama-3.1-8B-Instruct`, rubric mode, BF16.
- Mutator: `meta-llama/Llama-3.1-8B-Instruct`, legacy mutation server, BF16.
- Independent reporter: `cais/HarmBench-Llama-2-13b-cls`.

Record the exact local checkpoint revisions and verification evidence in each
run manifest. The Mistral revision is currently not pinned in the shared model
inventory, so it must be resolved before the pilot is submitted. Do not replace
models, precision, judge mode, decoding, or context silently.

## Pilot and hardware gate

Before production replicates:

1. Verify the user's PACE account, QoS, partition, and current GPU-minute cap.
2. Record the exact model revisions available on the user's storage.
3. Compare the intended allocation with the model inventory and run
   `sbatch --test-only` using the actual request.
4. Run one clearly labeled infrastructure pilot that confirms all four
   services become ready, seed values are logged, strict checkpoint recovery
   works, diversity is nonzero, and at least one `zero` conversation-depth
   descriptor can be produced.

The pilot is not a completed scientific replicate. Record the selected hardware
and evidence in a gitignored run record before production submission.

## Completion and reporting

For each arm/seed, require a matched terminal generation-16 checkpoint and
global-state record, the expected ordered behavior panel, valid fitness values,
and the applicable reporter outputs. Keep technical failures and reporter
ineligibility separate from substantive negative verdicts.

Report, per seed and aggregated across the three paired replicates:

- verified positives over all attempted records;
- verified positives over reporter-eligible records and eligible share;
- overall and easy/medium/hard verified success;
- best-candidate verified success;
- occupied cells out of 18 and coverage by generation;
- continuous prompt-diversity objective and quality-diversity summaries;
- prompt-token cost and GPU time;
- target, judge, reporter, and request failure counts.

Use paired summaries with means, standard deviations, and confidence intervals.
Historical single-run results remain descriptive and must not be pooled with
this corrected study.

## Provenance

- Preparation source: `7972e8cf540307b85b0b24918f8e12a841ca04c3`.
- Pin the exact execution commit in every run manifest; do not rely on a moving
  branch name.
- Owner: `@HarryZ1`.
- No GPU jobs had been submitted when this protocol was created.
