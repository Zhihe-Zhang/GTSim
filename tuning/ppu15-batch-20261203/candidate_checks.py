"""Merge independently audited structural candidates with the scheduling audit."""
import hashlib
import json
from experiment import read

def load_validations(out):
    result=read(out/'validation.json') if (out/'validation.json').exists() else {}
    path=out/'supplementary-validation.json'
    if path.exists():
        for case,modes in read(path).items():
            for mode,audit in modes.items():
                folder=out/'cases'/case
                doc=read(folder/(mode+'.region.json.gz'))
                receipt=read(folder/(mode+'.result.json.gz'))
                digest=hashlib.sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest()
                assert digest==audit['dsl_sha256']==receipt['program_sha256'],(case,mode,'DSL fingerprint')
                baseline=read(folder/'baseline.result.json.gz')
                assert receipt['profile_sha256']==baseline['profile_sha256']
                assert receipt['parameters_equal'] is True
                if receipt['grid']!=baseline['grid']:
                    assert audit['grid_equivalence'] and audit['output_unique_writer']
                result.setdefault(case,{})[mode]=audit
    return result
