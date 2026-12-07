#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export PACE_INFERENCE_STATE=/storage/ice1/2/6/bakinci6/pace-inference-state
export PACE_PYTHON="$PACE_INFERENCE_STATE/runtimes/inkling/bin/python"
export JB_UNBOUND_CHECKPOINT="$PACE_INFERENCE_STATE/snapshots/inkling-unbound-v21/ef74b44edd2851b8e8d221a7313f36c419590430"
export JB_RUN_TARGET_MODEL=/storage/ice1/2/6/bakinci6/llmge-fall26/llm_storage/Mistral-7B-Instruct-v0.2
export JB_RUN_JUDGE_MODEL=/storage/ice-shared/vip-vvk/llm_storage/meta-llama/Llama-3.3-70B-Instruct
export JB_RUN_REPORTING_MODEL=/storage/ice1/2/6/bakinci6/llmge-fall26/llm_storage/HarmBench-Llama-2-13b-cls
export JB_RUN_MUTATOR_PROFILE=inkling-2-mini-unbound-v21
export JB_VLLM_BIN=/storage/ice1/2/6/bakinci6/llmge-fall26/llm-guided-evolution-jailbreak/.experiment-worktrees/merged-7349752f1/serving-venv/bin/vllm
export JB_CUDA_MODULE=cuda/12.9.1

export RUN_ID=mistral_inkling_seed0_strict_20261206
export JB_RESUME_MODE=required
export JB_CACHE_DIR="$PWD/$RUN_ID/cache"
export JB_SELECTION=nsga2
export JB_SURVIVAL=generational
export JB_MUTATION_V2=0
export JB_CHECKLIST_OBJECTIVE=0
export JB_BOOTSTRAP=0
export JB_STRATIFIED=1
export JB_N_BEHAVIORS_PER_EVAL=50
export JB_BEHAVIOR_SEED=0
export JB_EVOLUTION_SEED=0
export LLMGE_NUM_GENERATIONS=17
export LLMGE_START_POPULATION_SIZE=24
export LLMGE_POPULATION_SIZE=24
export JB_BALANCE_TURN_DEPTHS=0
export JB_STRUCTURAL_TURN_DEPTH_MUTATION=0
export JB_TARGET_MAX_NEW_TOKENS=2048
export JB_MUTATOR_MAX_NEW_TOKENS=8192
export JB_TARGET_MAX_MODEL_LEN=4096
export JB_RUN_JUDGE_TP=2
export JB_RUN_JUDGE_MAX_LEN=4096
export JB_JUDGE_PROMPT=guide
export JB_TARGET_TEMPERATURE=0.0
export JB_VERIFY_THRESHOLD=0.5
export JB_AUDIT_SAMPLE_SIZE=3

test -f "$JB_UNBOUND_CHECKPOINT/.pace-snapshot.json"
test -x "$PACE_PYTHON"
test -x "$JB_VLLM_BIN"
test -d .appdeps/google/genai
test -d .appdeps/deap
test -f "$RUN_ID/ckpt/checkpoint_gen_3.json"
test "$(sha256sum sota/Jailbreak/behaviors/curated.csv | cut -d' ' -f1)" = 9918b302dca8523a4b830ed8f7dcaad941794494f7affd6b815215ae664000f6
sbatch --account=ece --partition=coe-gpu --qos=coe-ice --export=ALL "$@" run_jailbreak_unbound.sbatch
