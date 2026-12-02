#!/usr/bin/env python3
"""Validate run_tools/model_inventory.json and render run_tools/model-inventory.md.

Standard library only, no network, no GPU. Usage:
  python3 scripts/model_inventory.py validate
  python3 scripts/model_inventory.py render            # write run_tools/model-inventory.md
  python3 scripts/model_inventory.py render --check    # fail if the document is stale

The JSON is the machine-readable source for evidence and hardware claims. Serving
profiles stay in the existing registries; validate() checks that they agree.
"""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = 'run_tools/model_inventory.json'
DOC = 'run_tools/model-inventory.md'
PACE = 'scripts/serving/pace/config/models.json'
SERVED = 'config/served_models.json'
UNBOUND = 'config/unbound-v21-checkpoint.json'
SNAPSHOTS = 'scripts/serving/pace/config/snapshots'
# The inventory is public: identities, hosts, device UUIDs and private paths stay out.
PRIVATE = re.compile(r'/home/|/storage/|/tmp/|[\w.+-]+@[\w-]+\.\w+|GPU-[0-9a-f]{8}|\b[a-z]{2,5}\d+(?:-\d+){3,}'
                     r'|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}')
REQUIRED_TOP = ('schema_version', 'as_of', 'vocabulary', 'hardware', 'policies', 'workloads',
                'slurm_observations', 'evidence', 'models', 'unknowns')
REQUIRED_MODEL = ('family', 'roles', 'identity', 'architecture', 'parameters', 'precision', 'checkpoint',
                  'runtime', 'reasoning', 'gpu_compatibility', 'context', 'memory', 'issues', 'restrictions',
                  'readiness')


def load(root=ROOT, name=INVENTORY):
    return json.loads((Path(root) / name).read_text())


def _claims(node, path=''):
    """Yield (path, claim) for every memory claim (dicts carrying a unit and status)."""
    if isinstance(node, dict):
        if 'unit' in node and 'status' in node and 'condition' in node:
            yield path, node
        else:
            for key, value in node.items():
                yield from _claims(value, f'{path}.{key}')
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _claims(value, f'{path}[{index}]')


def _registry(root, ref):
    """Return (repo, revision) for a registry reference, or raise KeyError."""
    root = Path(root)
    match = re.fullmatch(r'config/served_models\.json#models\.(.+)', ref)
    if match:
        item = json.loads((root / SERVED).read_text())['models'][match.group(1)]
        return item['model_id'], item.get('revision')
    match = re.fullmatch(r'scripts/serving/pace/config/models\.json#(.+)', ref)
    if match:
        item = json.loads((root / PACE).read_text())[match.group(1)]
        return item['repo'], item['revision']
    if ref == UNBOUND:
        item = json.loads((root / UNBOUND).read_text())
        return item['repo_id'], item['revision']
    raise KeyError(ref)


def validate(doc, root=ROOT):
    root = Path(root)
    errors = []

    def err(text):
        errors.append(text)

    for key in REQUIRED_TOP:
        if key not in doc:
            err(f'missing top-level key {key}')
    if errors:
        return errors
    if doc['schema_version'] != 1:
        err(f"unsupported schema_version {doc['schema_version']}")
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', doc['as_of']):
        err('as_of must be YYYY-MM-DD')
    claim_status = set(doc['vocabulary']['claim_status'])
    qualification = set(doc['vocabulary']['local_qualification'])
    readiness = set(doc['vocabulary']['readiness'])
    state = set(doc['vocabulary']['checkpoint_state'])
    evidence = doc['evidence']
    models = doc['models']
    served_keys = set(json.loads((root / SERVED).read_text())['models'])
    pace_keys = set(json.loads((root / PACE).read_text()))

    for job, item in evidence.items():
        if job != item.get('job_id'):
            err(f'evidence {job}: key and job_id differ')
        for name in ('date', 'gpu', 'gpus', 'purpose', 'outcome', 'models', 'slurm_state'):
            if item.get(name) in (None, ''):
                err(f'evidence {job}: missing {name}')
        for model in item.get('models', []):
            if model not in models:
                err(f'evidence {job}: unknown model {model}')
        for file in item.get('files', []):
            if not re.fullmatch(r'[0-9a-f]{64}', file.get('sha256', '')):
                err(f'evidence {job}: {file.get("name")} lacks a SHA-256')
            if '/' in file['name']:
                err(f'evidence {job}: record a file name, not a private path')

    for name, model in models.items():
        where = f'model {name}'
        for key in REQUIRED_MODEL:
            if key not in model:
                err(f'{where}: missing {key}')
        if any(key not in model for key in REQUIRED_MODEL):
            continue
        identity = model['identity']
        if not identity.get('repo_id'):
            err(f'{where}: repo_id missing')
        revision = identity.get('revision')
        if revision is None:
            if 'UNKNOWN' not in identity.get('revision_status', ''):
                err(f'{where}: revision missing without an UNKNOWN explanation')
        elif not re.fullmatch(r'[0-9a-f]{40}', revision):
            err(f'{where}: revision is not a full commit hash')
        for ref in identity['registry_refs']:
            if ref.startswith('pending:'):
                if model['readiness']['status'].startswith('READY'):
                    err(f'{where}: pending registry reference cannot be READY')
                continue
            try:
                repo, reg_revision = _registry(root, ref)
            except (KeyError, FileNotFoundError):
                err(f'{where}: registry reference does not resolve: {ref}')
                continue
            if repo != identity['repo_id']:
                err(f'{where}: {ref} names {repo}, inventory names {identity["repo_id"]}')
            if reg_revision and reg_revision != revision:
                err(f'{where}: {ref} pins {reg_revision}, inventory records {revision}')
        checkpoint = model['checkpoint']
        if checkpoint['state'] not in state:
            err(f'{where}: unknown checkpoint state {checkpoint["state"]}')
        for label in ('weights', 'staged', 'repo_full'):
            item = checkpoint.get(label)
            if item and (abs(item['gb'] - item['bytes'] / 1e9) > 1e-2
                         or abs(item['gib'] - item['bytes'] / 2 ** 30) > 1e-2):
                err(f'{where}: {label} GB/GiB do not match bytes')
        if model['readiness']['status'] not in readiness:
            err(f'{where}: unknown readiness {model["readiness"]["status"]}')
        for entry in model['gpu_compatibility']:
            if entry['status'] not in claim_status:
                err(f'{where}: unknown compatibility status {entry["status"]}')
            if entry['local_qualification'] not in qualification:
                err(f'{where}: unknown local_qualification {entry["local_qualification"]}')
            if entry['gpu'] not in {key.upper() for key in doc['hardware']}:
                err(f'{where}: unknown GPU {entry["gpu"]}')
            if entry['tensor_parallel'] < 1 or entry['gpus'] < entry['tensor_parallel']:
                err(f'{where}: GPU count must be at least the tensor-parallel size')
            if entry['status'] == 'MEASURED' and not entry['evidence']:
                err(f'{where}: MEASURED compatibility without evidence ({entry["condition"]})')
            if entry['local_qualification'].startswith('QUALIFIED') and entry['status'] != 'MEASURED':
                err(f'{where}: QUALIFIED compatibility must be MEASURED ({entry["condition"]})')
            if entry['status'] == 'INCOMPATIBLE' and not entry['evidence'] and 'arithmetic' not in entry['condition']:
                err(f'{where}: INCOMPATIBLE needs a cited run or stated arithmetic ({entry["condition"]})')
            for job in entry['evidence']:
                if job not in evidence:
                    err(f'{where}: unknown evidence {job}')
        for path, claim in _claims(model['memory']):
            if claim['status'] not in claim_status:
                err(f'{where}{path}: unknown status {claim["status"]}')
            if claim['status'] == 'MEASURED' and not claim['evidence']:
                err(f'{where}{path}: MEASURED without evidence')
            if claim['status'] == 'ESTIMATED' and not claim.get('method'):
                err(f'{where}{path}: ESTIMATED without a method')
            if claim['status'] == 'UNKNOWN' and claim['value'] is not None:
                err(f'{where}{path}: UNKNOWN must not carry a value')
            if claim['status'] != 'UNKNOWN' and not isinstance(claim['value'], (int, float)):
                err(f'{where}{path}: value must be numeric')
            for job in claim['evidence']:
                if job not in evidence:
                    err(f'{where}{path}: unknown evidence {job}')
        if model['precision'].get('required') and not any(
                entry['status'] == 'MEASURED' and entry['local_qualification'] == 'QUALIFIED'
                for entry in model['gpu_compatibility']):
            err(f'{where}: required precision has no qualified measured configuration')

    # Every registry entry must be represented so additions cannot bypass the inventory.
    refs = {ref for model in models.values() for ref in model['identity']['registry_refs']}
    for key in served_keys:
        if f'config/served_models.json#models.{key}' not in refs:
            err(f'served_models.json entry {key} is not represented in the inventory')
    for key in pace_keys:
        if f'scripts/serving/pace/config/models.json#{key}' not in refs:
            err(f'PACE models.json entry {key} is not represented in the inventory')

    # Staged payload sizes must match the manifests.
    for name, alias in (('nemotron-3.5-lightning', 'lightning'), ('nemotron-3.5-super-vl', 'super-vl'),
                        ('inkling-2-mini', 'inkling'), ('muse-glimmer-30b-fp8-block', 'muse')):
        manifest = json.loads((root / SNAPSHOTS / f'{alias}.json').read_text())
        expected = sum(item['bytes'] for item in manifest.values())
        recorded = models[name]['checkpoint'].get('staged', {}).get('bytes')
        if recorded != expected:
            err(f'{name}: staged bytes {recorded} differ from manifest total {expected}')
    unbound = json.loads((root / UNBOUND).read_text())
    if models['inkling-2-mini-unbound-v21']['checkpoint']['staged']['bytes'] != sum(
            item['bytes'] for item in unbound['files'].values()):
        err('inkling-2-mini-unbound-v21: staged bytes differ from the checkpoint manifest')

    for workload in doc['workloads']:
        for config in workload['configurations']:
            if config['status'] not in claim_status or config['local_qualification'] not in qualification:
                err(f"workload {workload['id']}: unknown status or qualification")
            if config['status'] == 'MEASURED' and not config['evidence']:
                err(f"workload {workload['id']}: MEASURED without evidence")
            for job in config['evidence']:
                if job not in evidence:
                    err(f"workload {workload['id']}: unknown evidence {job}")
            if 'FP8' in config['precision'] and config['local_qualification'] != 'NOT_SUITABLE_FOR_BF16':
                err(f"workload {workload['id']}: FP8 configuration must be marked NOT_SUITABLE_FOR_BF16")
    for item in doc['unknowns']:
        if not all(item.get(key) for key in ('id', 'question', 'needed')):
            err(f'unknown entry incomplete: {item}')
    for match in PRIVATE.finditer(json.dumps(doc)):
        err(f'private identifier in public inventory: {match.group(0)[:12]}')
    return errors


# --- rendering ---------------------------------------------------------------
def _fmt(value):
    if value is None:
        return 'UNKNOWN'
    if isinstance(value, float) and value == int(value) and abs(value) >= 1000:
        return f'{int(value):,}'
    if isinstance(value, (int, float)):
        return f'{value:,}' if isinstance(value, int) or abs(value) >= 1000 else f'{value:g}'
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _cell(text):
    return str(text).replace('|', '\\|').replace('\n', ' ')


def _claim_line(claim):
    value = _fmt(claim['value']) if claim['value'] is not None else 'UNKNOWN'
    line = f"{value} {claim['unit']} [{claim['status']}] {claim['condition']}"
    if claim['evidence']:
        line += ' (jobs ' + ', '.join(claim['evidence']) + ')'
    if claim.get('method'):
        line += f" (method: {claim['method']})"
    if claim.get('note'):
        line += f" ({claim['note']})"
    return line


def _claim_group(memory, key):
    item = memory.get(key)
    if item is None:
        return []
    return item if isinstance(item, list) else [item]


def render(doc):
    out = []

    def w(line):
        out.append(line.rstrip())

    w('<!-- Generated by scripts/model_inventory.py from run_tools/model_inventory.json. Do not edit by hand. -->')
    w('# Model inventory')
    w('')
    w(f"As of {doc['as_of']}. Machine-readable source: [model_inventory.json](model_inventory.json).")
    w('Hardware selection follows the [hardware allocation procedure](hardware-allocation-procedure.md).')
    w('')
    w('This file is the evidence and hardware-claim inventory. Serving profiles remain authoritative in')
    w('[config/served_models.json](../config/served_models.json) and')
    w('[scripts/serving/pace/config/models.json](../scripts/serving/pace/config/models.json); cross-references')
    w('are checked by [scripts/model_inventory.py](../scripts/model_inventory.py).')
    w('')
    w('## Claim vocabulary')
    w('')
    w('| Status | Meaning |')
    w('| --- | --- |')
    for key, value in doc['vocabulary']['claim_status'].items():
        w(f'| {key} | {_cell(value)} |')
    w('')
    w('Local qualification (separate from the claim status):')
    w('')
    for key, value in doc['vocabulary']['local_qualification'].items():
        w(f'- **{key}**: {value}.')
    w('')
    w('Never read a checkpoint size as GPU memory: device use adds KV cache, runtime overhead and, for '
      'multi-GPU services, per-rank copies. Peak device numbers below include preallocated KV cache and '
      'utilization settings, so they are observed usage and not minimum requirements.')
    w('')
    w('## Team policies')
    w('')
    for policy in doc['policies']:
        w(f"- **{policy['id']}**: {policy['text']}")
    w('')
    w('## GPU facts used in the claims')
    w('')
    for key, item in doc['hardware'].items():
        w(f"- **{key.upper()}** ({item['name']}): nvidia-smi total {item['nvidia_smi_total_mib']:,} MiB "
          f"(MEASURED), vLLM visible {item['vllm_visible_gib']} GiB per device (MEASURED, job logs), "
          f"{item['gpus_per_node']} GPUs per node, scheduler constraint `{item['constraint']}`.")
    w('')
    w('## PACE observations (dated)')
    w('')
    obs = doc['slurm_observations']
    w(f"Observed {obs['observed_at']} by {obs['basis']}. Re-query before any submission; the values below are "
      'a snapshot.')
    w('')
    w(f"- QoS `{obs['qos_limits']['name']}` per-job limit: {obs['qos_limits']['per_job_gpu_minutes']} GPU-minutes, "
      f"{obs['qos_limits']['per_job_cpu_minutes']} CPU-minutes. "
      f"{obs['qos_limits']['note']}")
    for name, item in obs['partitions'].items():
        w(f"- `{name.replace('_', '-')}`: MaxTime {item['max_time']}, GPUs {item['gpus']}.")
    for item in obs['findings']:
        w(f'- {item}')
    w('')
    w('## Models at a glance')
    w('')
    w('| Model ID | Repository @ revision | Parameters (nominal) | Weights on disk | Checkpoint state | Readiness |')
    w('| --- | --- | --- | --- | --- | --- |')
    for key, model in doc['models'].items():
        identity = model['identity']
        revision = identity['revision'][:12] if identity['revision'] else 'UNKNOWN'
        weights = model['checkpoint']['weights']
        params = model['parameters']
        total = params['total_nominal'] + (f" ({params['active_nominal']} active)" if params.get('active_nominal') else '')
        w(f"| `{key}` | {identity['repo_id']} @ `{revision}` | {_cell(total)} | {weights['bytes']:,} B = {weights['gb']:g} GB = {weights['gib']:g} GiB | "
          f"{model['checkpoint']['state']} | {model['readiness']['status']} |")
    w('')
    for key, model in doc['models'].items():
        _render_model(w, key, model)
    w('## Workloads')
    w('')
    for workload in doc['workloads']:
        w(f"### {workload['id']}")
        w('')
        w(f"{workload['description']} Services: {', '.join(workload['services'])}.")
        w('')
        w('| GPUs | Layout | Judge precision | Status | Local qualification | Evidence | Note |')
        w('| --- | --- | --- | --- | --- | --- | --- |')
        for config in workload['configurations']:
            w(f"| {config['gpus']} x {config['gpu']} | {_cell(config['gpu_layout'])} | {_cell(config['precision'])} | "
              f"{config['status']} | {config['local_qualification']} | {', '.join(config['evidence']) or 'none'} | {_cell(config['note'])} |")
        w('')
    w('## Evidence index')
    w('')
    w('Raw logs are not published. The file names and SHA-256 digests let an authorised team member confirm a')
    w('retained record. `historical` marks older layouts.')
    w('')
    w('| Job | Date | GPUs | Models | State | Outcome |')
    w('| --- | --- | --- | --- | --- | --- |')
    for job, item in doc['evidence'].items():
        tag = ' (historical)' if item.get('historical') else ''
        w(f"| {job}{tag} | {item['date']} | {item['gpus']} x {item['gpu']} | {', '.join(item['models'])} | {_cell(item['slurm_state'])} | {_cell(item['outcome'])} |")
    w('')
    for job, item in doc['evidence'].items():
        if item.get('files') or item.get('notes') or item.get('judge_precision'):
            w(f'- **{job}**: ' + '; '.join(
                ([f"{item['purpose']}"] if item.get('purpose') else [])
                + ([f"judge precision: {item['judge_precision']}"] if item.get('judge_precision') else [])
                + ([f"note: {item['notes']}"] if item.get('notes') else [])
                + [f"file `{file['name']}` sha256 `{file['sha256']}`" for file in item.get('files', [])]))
    w('')
    w('## Outstanding unknowns')
    w('')
    w('| ID | Question | Evidence needed |')
    w('| --- | --- | --- |')
    for item in doc['unknowns']:
        w(f"| `{item['id']}` | {_cell(item['question'])} | {_cell(item['needed'])} |")
    w('')
    w('## Related documents')
    w('')
    for path in ('run_tools/README.md', 'run_tools/hardware-allocation-procedure.md', 'run_tools/agent-directives.md',
                 'docs/shared-model-serving.md', 'docs/unbound-serving.md', 'docs/overnight-operations.md',
                 'scripts/serving/pace/README.md', 'scripts/serving/pace/docs/qualification.md',
                 'sota/Jailbreak/README.md', 'AGENTS.md'):
        target = path[len('run_tools/'):] if path.startswith('run_tools/') else f'../{path}'
        w(f'- [{path}]({target})')
    w('')
    return '\n'.join(out)


def _render_model(w, key, model):
    identity = model['identity']
    w(f'## {key}')
    w('')
    w(f"Family: {model['family']}. Roles: {', '.join(model['roles'])}.")
    w('')
    w(f"- Repository: `{identity['repo_id']}`")
    w(f"- Revision: `{identity['revision']}`" if identity['revision'] else '- Revision: UNKNOWN (not pinned)')
    w(f"- Revision status: {identity['revision_status']}. Registry: {', '.join(identity['registry_refs']) or 'none'} (identity source: {identity['identity_source']}).")
    arch = model['architecture']
    w(f"- Architecture: {', '.join(f'{k}={_fmt(v)}' for k, v in arch.items())}.")
    params = model['parameters']
    w(f"- Parameters: {params['total_nominal']}" + (f", active {params['active_nominal']}" if params.get('active_nominal') else '')
      + f"; tensor elements {params['safetensors_elements']:,} ({params['status']}). {params['source']}.")
    precision = model['precision']
    w(f"- Precision: weights {precision['weights']}; activations {precision['activations']}."
      + (' **Required by team policy.**' if precision.get('required') else '') + f" Rule: {precision['rule']}")
    checkpoint = model['checkpoint']
    for label in ('weights', 'staged', 'repo_full'):
        item = checkpoint.get(label)
        if item:
            extra = f" ({item['files']})" if item.get('files') else ''
            w(f"- Checkpoint {label}: {item['bytes']:,} B = {item['gb']:g} GB = {item['gib']:g} GiB{extra}.")
    w(f"- Checkpoint location: {checkpoint['local_path_root']}. State: {checkpoint['state']}.")
    w(f"- Verification: {checkpoint['verification']['status']}: {checkpoint['verification']['detail']}")
    runtime = model['runtime']
    w(f"- Runtime: {runtime['engine']}. Launch: {runtime['launch']}. {runtime['compatibility']}")
    reasoning = model['reasoning']
    w(f"- Reasoning: {'yes' if reasoning['native'] else 'no'}; parser {reasoning['parser']}. {reasoning['budget_note']}")
    context = model['context']
    w(f"- Context: config max {_fmt(context['config_max_position_embeddings'])}; measured served {context['measured_served'] or 'none'}. {context['note']}")
    w('')
    w('GPU compatibility:')
    w('')
    w('| GPU | TP | GPUs | Status | Local qualification | Conditions | Evidence |')
    w('| --- | --- | --- | --- | --- | --- | --- |')
    for entry in model['gpu_compatibility']:
        w(f"| {entry['gpu']} | {entry['tensor_parallel']} | {entry['gpus']} | {entry['status']} | {entry['local_qualification']} | "
          f"{_cell(entry['condition'])}{(' ' + _cell(entry['note'])) if entry['note'] else ''} | {', '.join(entry['evidence']) or 'none'} |")
    w('')
    w('Memory claims:')
    w('')
    memory = model['memory']
    for group in ('weights', 'kv_bytes_per_token', 'kv_capacity', 'estimates', 'peak_gpu'):
        for claim in _claim_group(memory, group):
            w(f'- {group}: {_claim_line(claim)}')
    if model['issues']:
        w('')
        w('Known issues:')
        w('')
        for item in model['issues']:
            w(f'- {item}')
    if model['restrictions']:
        w('')
        w('Serving restrictions:')
        w('')
        for item in model['restrictions']:
            w(f'- {item}')
    readiness = model['readiness']
    w('')
    w(f"Deployment readiness ({readiness['as_of']}): **{readiness['status']}**. {readiness['note']}")
    w('')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['validate', 'render'])
    parser.add_argument('--check', action='store_true', help='with render, verify the committed document is current')
    args = parser.parse_args(argv)
    doc = load()
    errors = validate(doc)
    if errors:
        for item in errors:
            print(f'ERROR: {item}', file=sys.stderr)
        return 1
    text = render(doc)
    path = ROOT / DOC
    if args.action == 'validate':
        print(f'{len(doc["models"])} models and {len(doc["evidence"])} evidence records valid')
        return 0
    if args.check:
        if not path.is_file() or path.read_text() != text:
            print(f'ERROR: {DOC} is stale; run scripts/model_inventory.py render', file=sys.stderr)
            return 1
        print(f'{DOC} is current')
        return 0
    path.write_text(text)
    print(f'wrote {DOC}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
