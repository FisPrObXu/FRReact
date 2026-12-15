"""Load a separately qualified CT runtime, never a sample's study directory."""
from datetime import datetime
import json
import os
from pathlib import Path

from project_results.store import sha256_file

DRIVER = Path(__file__).resolve().parent
ROOT = DRIVER.parents[1]
CONTROL = ROOT/'var/run/ct'
INPUTS = ROOT/'var/qualified-ct'
CONTRACT = INPUTS/'contract.json'
LIMITS = dict(initial_s=86400., minimum_s=86400., maximum_s=31557600./2., transport_limit_s=0.2)
ADVANCE_FRACTION = .5
THREADS = {k+'_NUM_THREADS':'1' for k in ('OMP','OPENBLAS','MKL','NUMEXPR','NUMBA')}


def read(path):
    return json.loads(path.read_bytes())


def now():
    return datetime.now().astimezone().isoformat()


def checked_contract():
    if not CONTRACT.is_file():
        raise ValueError('Full CT requires independent qualification in var/qualified-ct. Use the synthetic native pair for installation QA.')
    if sha256_file(CONTRACT) != (INPUTS/'contract.sha256').read_text().strip():
        raise ValueError('CT qualification changed')
    data = read(CONTRACT)
    if data['schema'] != 'frreact.ct-qualification/1' or data['threads'] != THREADS:
        raise ValueError('Unexpected qualification or thread policy')
    required = {str(p.relative_to(ROOT)) for folder in (DRIVER, ROOT/'frreact_core/geochemistry/v250')
                for p in folder.rglob('*.py')}
    required.update('var/qualified-ct/'+p for p in ('phase-review/sources.json','fluids/native-feeds.json',
                    'fluids/registration-fluids.json','fluids/rm-readback.json','fluids/manifest.json'))
    if not required <= data['files'].keys() or not data['libraries']:
        raise ValueError('Missing qualified CT sources or libraries')
    for name, expected in {**data['files'], **data['libraries']}.items():
        if sha256_file(ROOT/name) != expected:
            raise ValueError('Changed CT dependency '+name)
    return data


FOLDER = INPUTS/'fluids'


def validated_inputs():
    contract = checked_contract()
    manifest = read(FOLDER/'manifest.json')
    receipt = read(FOLDER/'rm-readback.json')
    if not (manifest['source_verified'] and manifest['aqueous_native_passed'] and manifest['contact_passed']
            and manifest['rm_readback']=='passed' and receipt['status']=='passed'
            and receipt['database_sha256']==manifest['database_sha256']
            and receipt['native_library_sha256']==manifest['native_sha256'] in contract['libraries'].values()
            and receipt['manifest_sha256']==sha256_file(FOLDER/'manifest.json')
            and receipt['checker_sha256']==contract['fluid_checker_sha256']):
        raise ValueError('Unqualified solution library or database')
    for key,row in manifest['summary'].items():
        item = receipt['results'][key]
        if item['status']!='passed' or item['raw_sha256']!=row['raw_sha256']:
            raise ValueError('Fluid readback mismatch '+key)
    return manifest,receipt
