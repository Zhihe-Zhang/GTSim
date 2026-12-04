"""Audit sealed source bindings and independently count GEMM cube and output work."""
import hashlib
import json
from math import prod
from pathlib import Path
import sys

from experiment import read, save

OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OUT / 'engine/scripts'))
from gtsim_tile_bundle import validate
from gtsim_region_model import Profile, default_profile
from gtsim_region_parameters import describe


def cube_flops(document):
    templates = {t['id']: t for t in document['templates']}
    total = 0
    for phase in document['phases']:
        for region in phase['regions']:
            template = templates[region['template']]
            for operation in template['operations']:
                if operation['kind'] == 'cube':
                    total += (2 * prod(operation['mnk']) * operation.get('repeat', 1)
                              * template['chunks'] * phase['iterations'])
    return total * prod(document['grid']) * document.get('lanes', 1)


def audit(row, profile):
    name = row['name']
    folder = OUT / 'source' / name
    result = dict(passed=False, eligible=False, numerical_reference=False,
                  scope='sealed compiler lineage, exact bindings and parameters; GEMM shape work where applicable')
    try:
        case = read(folder / 'case.json')
        case = case.get('spec', case)
        report = read(folder / 'report.json')
        bundle = read(folder / 'bundle.json.gz')
        stages, associations = validate(bundle)
        binding = bundle['provenance']['bindings']
        for key in ('name', 'family', 'shapes', 'options', 'source_symbol'):
            assert row[key] == case[key] == binding[key], ('binding', key)
        assert describe(profile) == report['effective_parameters'], 'effective parameters'
        inputs = read(folder / 'tile_inputs.json')
        result['input_file_sha256'] = hashlib.sha256((folder/'tile_inputs.json').read_bytes()).hexdigest()
        assert result['input_file_sha256'] == report['inputs_sha256'], 'integer input hash'
        result['compiler_commit'] = bundle['provenance']['compiler_commit']
        result['bundle_sha256'] = bundle['bundle_sha256']
        result['stage_hashes'] = {k: v.get('sha256') for k,v in bundle['artifacts'].items()}
        result['origin_count'] = len(bundle['origins'])
        result['association_count'] = len(associations)
        result['effective_parameters_equal'] = True
        path = OUT / 'cases' / name / 'baseline.region.json.gz'
        document = read(path)
        if document['schema'] == 'gtsim.region.family.v1':
            assert document['source'] == bundle
            assert document['inputs'] == inputs
            result['family_source_and_inputs_equal'] = True
        if row['family'] in ('fp8_gemm_kernel', 'fp4_gemm_kernel'):
            shape = row['shapes']
            expected = 2 * shape['M'] * shape['N'] * shape['K']
            actual = cube_flops(document)
            assert actual == expected, ('cube useful shape FLOPs', actual, expected)
            expected_output = shape['M'] * shape['N'] * 2
            recorded_output = report['accounting']['work']['logical_bytes:write']
            assert recorded_output == expected_output, ('BF16 output bytes', recorded_output, expected_output)
            result['independent_gemm_work'] = dict(cube_flops=actual, expected_cube_flops=expected,
                                                   output_bytes=recorded_output, expected_output_bytes=expected_output)
        result.update(passed=True, eligible=True, reason='source bindings and compiler lineage accepted; applicable independent shape checks passed')
    except Exception as error:
        result['reason'] = f'{type(error).__name__}: {error}'
    return result


if __name__ == '__main__':
    profile = Profile(default_profile(), model='basic')
    results = {row['name']: audit(row, profile) for row in read(OUT/'baseline.json')['cases']}
    save(OUT/'source-audit.json', results)
    print('passed', sum(r['passed'] for r in results.values()), 'of', len(results))
    for name, result in results.items():
        if not result['passed']:
            print(name, result['reason'])
