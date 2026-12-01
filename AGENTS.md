# Instructions for coding agents

Before any change that touches model integration, inference or a Slurm
submission, start in [run_tools/](run_tools/README.md) and read:

1. [run_tools/README.md](run_tools/README.md): how to use these files
2. [run_tools/agent-directives.md](run_tools/agent-directives.md): the rules you must follow
3. [run_tools/model-inventory.md](run_tools/model-inventory.md) and
   [run_tools/model_inventory.json](run_tools/model_inventory.json): model facts and evidence
4. [run_tools/hardware-allocation-procedure.md](run_tools/hardware-allocation-procedure.md): how to choose GPUs

There is no universal GPU count. Do not change model precision silently, and
keep the Llama 3.3 70B judge at BF16 wherever an experiment requires it.
