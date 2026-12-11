"""Standard-library-only fixed-material contract validation."""
import json
import hashlib
from pathlib import Path

def read_contract(path):
    contract = json.loads(Path(path).read_text())
    selected = Path(contract['selection_path'])
    if hashlib.sha256(selected.read_bytes()).hexdigest() != contract['selection_sha256']:
        raise ValueError('fixed kappa selection hash changed')
    selection = json.loads(selected.read_text())
    ids = selection['material_ids']
    if len(ids) != 8 or len(set(ids)) != 8 or set(ids) != {r['material_id'] for r in selection['rows']}:
        raise ValueError('expected exactly eight fixed unique kappa materials')
    for group in ('baseline_relative_low_error', 'baseline_relative_high_error'):
        if sum(r['selection_group'] == group for r in selection['rows']) != 4:
            raise ValueError('expected four materials per kappa group')
    return contract, selection

