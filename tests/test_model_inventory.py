"""Deterministic checks for the model inventory. No network, GPU or model weights."""
import copy
import importlib.util
import json
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('model_inventory', ROOT / 'scripts' / 'model_inventory.py')
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)

REQUESTED_FAMILIES = {
    'GPT-OSS-20B', 'GPT-OSS-120B', 'Devstral Small 2 24B', 'Mistral 7B', 'Llama 3.1 8B', 'Llama 3.3 70B',
    'Muse Glimmer', 'NVIDIA Nemotron 3.5 Lightning', 'NVIDIA Nemotron 3.5 Super VL', 'Inkling 2 Mini',
    'Inkling 2 Mini Unbound v2.1', 'HarmBench Llama 2 13B (classifier)'}


@pytest.fixture
def doc():
    return copy.deepcopy(inventory.load(ROOT))


def errors(doc):
    return '\n'.join(inventory.validate(doc, ROOT))


def test_committed_inventory_is_valid(doc):
    assert inventory.validate(doc, ROOT) == []


def test_rendered_document_matches_json(doc):
    assert (ROOT / inventory.DOC).read_text() == inventory.render(doc)


def test_every_requested_model_is_covered(doc):
    assert {model['family'] for model in doc['models'].values()} == REQUESTED_FAMILIES


def test_agent_directives_name_files_that_exist():
    root = (ROOT / 'AGENTS.md').read_text()
    directives = (ROOT / 'run_tools' / 'agent-directives.md').read_text()
    for name in ('README.md', 'agent-directives.md', 'model-inventory.md', 'model_inventory.json',
                 'hardware-allocation-procedure.md'):
        assert f'run_tools/{name}' in root
        assert (ROOT / 'run_tools' / name).is_file()
    for path in ('docs/shared-model-serving.md', 'docs/unbound-serving.md', 'scripts/serving/pace/README.md'):
        assert path in directives
        assert (ROOT / path).is_file()


PUBLIC = [ROOT / 'AGENTS.md', *sorted((ROOT / 'run_tools').glob('*'))]


@pytest.mark.parametrize('path', [p for p in PUBLIC if p.suffix == '.md'], ids=lambda p: p.name)
def test_relative_links_resolve(path):
    for target in re.findall(r'\]\(([^)#\s]+)(?:#[^)]*)?\)', path.read_text()):
        if not target.startswith(('http://', 'https://')):
            assert (path.parent / target).exists(), target


@pytest.mark.parametrize('path', PUBLIC, ids=lambda p: p.name)
def test_published_files_carry_no_private_identifiers(path):
    assert inventory.PRIVATE.search(path.read_text()) is None


def test_published_files_do_not_use_retired_locations():
    for path in PUBLIC:
        for old in ('docs/model-inventory.md', 'config/model_inventory.json', 'docs/hardware-allocation-procedure.md'):
            assert old not in path.read_text(), path


def test_documents_agree_with_inventory_paths(doc):
    for path in doc['sources_of_truth'].values():
        if '*' not in path:
            assert (ROOT / path).is_file(), path


def test_job_7442702_is_not_presented_as_validated(doc):
    record = doc['evidence']['7442702']
    assert 'NOT VALIDATED' in record['outcome'] and 'UNSUITABLE' in record['judge_precision']
    for model in doc['models'].values():
        for entry in model['gpu_compatibility']:
            if entry['local_qualification'].startswith('QUALIFIED'):
                assert '7442702' not in entry['evidence']


def test_judge_precision_requirement_is_encoded(doc):
    judge = doc['models']['llama-3.3-70b']
    assert judge['precision']['required'] and 'BF16' in judge['precision']['weights']
    for entry in judge['gpu_compatibility']:
        if 'FP8' in entry['condition']:
            assert entry['local_qualification'] == 'NOT_SUITABLE_FOR_BF16'


@pytest.mark.parametrize('change,message', [
    (lambda d: d['models']['gpt-oss-20b']['identity'].update(revision='0' * 40), 'pins 6cee5e81'),
    (lambda d: d['models']['inkling-2-mini']['identity'].update(repo_id='other/model'), 'inventory names other/model'),
    (lambda d: d['models']['gpt-oss-20b']['identity'].update(registry_refs=['config/served_models.json#models.gone']),
     'does not resolve'),
    (lambda d: d['models'].pop('devstral-small-2-24b'), 'devstral-small-2-24b is not represented'),
    (lambda d: d['models']['inkling-2-mini']['checkpoint']['staged'].update(bytes=1, gb=0, gib=0), 'manifest total'),
    (lambda d: d['models']['gpt-oss-20b']['checkpoint']['weights'].update(gib=99), 'GB/GiB do not match'),
    (lambda d: d['models']['gpt-oss-20b']['memory']['weights'].update(evidence=[]), 'MEASURED without evidence'),
    (lambda d: d['models']['gpt-oss-20b']['memory']['weights'].update(evidence=['1']), 'unknown evidence 1'),
    (lambda d: d['models']['mistral-7b']['memory']['weights'].pop('method'), 'ESTIMATED without a method'),
    (lambda d: d['models']['inkling-2-mini']['memory']['kv_bytes_per_token'].update(value=1), 'UNKNOWN must not carry'),
    (lambda d: d['models']['devstral-small-2-24b']['gpu_compatibility'][0].update(local_qualification='QUALIFIED'),
     'QUALIFIED compatibility must be MEASURED'),
    (lambda d: d['models']['gpt-oss-20b']['gpu_compatibility'][0].update(status='PROBABLY'), 'unknown compatibility'),
    (lambda d: d['models']['gpt-oss-20b']['gpu_compatibility'][0].update(tensor_parallel=4), 'at least the tensor-parallel'),
    (lambda d: d['models']['llama-3.3-70b']['gpu_compatibility'][0].update(local_qualification='OBSERVED'),
     'no qualified measured configuration'),
    (lambda d: d['models']['muse-glimmer-30b-bf16']['readiness'].update(status='READY_WITHIN_QUALIFIED_SCOPE'),
     'pending registry reference cannot be READY'),
    (lambda d: next(c for c in d['workloads'][0]['configurations'] if 'FP8' in c['precision']).update(
        local_qualification='QUALIFIED'), 'must be marked NOT_SUITABLE_FOR_BF16'),
    (lambda d: d['evidence']['7001848']['files'][0].update(sha256='short'), 'lacks a SHA-256'),
    (lambda d: d['evidence']['7001848']['files'][0].update(name='x/y'), 'not a private path'),
    (lambda d: d['models']['mistral-7b']['issues'].append('/home/' + 'someone/x'), 'private identifier'),
    (lambda d: d['models']['mistral-7b']['issues'].append('ran on abc1-1-02-003-4-0'), 'private identifier'),
    (lambda d: d['models']['mistral-7b']['issues'].append('person' + '@example.org'), 'private identifier'),
    (lambda d: d['models']['mistral-7b']['identity'].update(revision_status='pinned'), 'without an UNKNOWN explanation'),
    (lambda d: d.pop('evidence'), 'missing top-level key evidence'),
])
def test_validator_rejects_bad_inventory(doc, change, message):
    change(doc)
    assert message in errors(doc)


def test_new_registry_profile_must_be_inventoried(doc, tmp_path):
    for path in (inventory.SERVED, inventory.PACE, inventory.UNBOUND):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text((ROOT / path).read_text())
    (tmp_path / inventory.SNAPSHOTS).mkdir(parents=True)
    for manifest in (ROOT / inventory.SNAPSHOTS).glob('*.json'):
        (tmp_path / inventory.SNAPSHOTS / manifest.name).write_text(manifest.read_text())
    assert inventory.validate(doc, tmp_path) == []
    registry = json.loads((tmp_path / inventory.SERVED).read_text())
    registry['models']['new-model'] = {'model_id': 'example/new-model'}
    (tmp_path / inventory.SERVED).write_text(json.dumps(registry))
    assert any('new-model is not represented' in item for item in inventory.validate(doc, tmp_path))
