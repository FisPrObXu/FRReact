"""Build the G1 gas-property overlay from individual registered PHASES entries."""
from hashlib import sha256
import math
import re

from geochemistry.rc3.fluids import database


GASES=('O2(g)','H2(g)','CO2(g)','H2S(g)','CH4(g)','H2O(g)')
INVALID_VALIDATION='INVALID_GAS_PROPERTIES'
REQUALIFY='此 G1 结果使用了旧气体物性，须从未反应初态重新验收。可打开原始归档和纠错说明。'
_PHASE_NAME=re.compile(r'[A-Za-z0-9_().:+-]+')
_PROPERTIES=('T_c','P_c','Omega')
_PROPERTY=re.compile(r'-?(t_c|p_c|omega)\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)',re.I)
_END={'EXCHANGE_MASTER_SPECIES','EXCHANGE_SPECIES','SURFACE_MASTER_SPECIES','SURFACE_SPECIES',
      'SOLUTION_MASTER_SPECIES','SOLUTION_SPECIES','RATES','END','NAMED_EXPRESSIONS',
      'PITZER','SIT','ISOTOPES','CALCULATE_VALUES','LLNL_AQUEOUS_MODEL_PARAMETERS'}


def _gas_entries(text):
    lines=[value for line in text.splitlines() if (value:=line.split('#',1)[0].strip())]
    start=lines.index('PHASES')+1
    stop=next((i for i in range(start,len(lines)) if lines[i] in _END),len(lines))
    names=[i for i in range(start,stop-1) if _PHASE_NAME.fullmatch(lines[i])
           and not lines[i].startswith('-') and '=' in lines[i+1]]
    entries={}
    for a,b in zip(names,names[1:]+[stop],strict=True):
        gas=lines[a]
        if gas in GASES:
            if gas in entries:
                raise ValueError(f'Duplicate gas phase in PHASES: {gas}')
            entries[gas]=lines[a:b]
    if entries.keys()!=set(GASES):
        raise ValueError(f'PHASES is missing registered gases: {sorted(set(GASES)-entries.keys())}')
    return entries


def _properties(entry):
    return [match for line in entry[2:] for chunk in line.split(';')
            if (match:=_PROPERTY.fullmatch(chunk.strip()))]


def overlay_from_text(thermoddem, reference):
    chemical=_gas_entries(thermoddem)
    physical=_gas_entries(reference)
    canonical={key.lower():key for key in _PROPERTIES}
    deck=['PHASES']
    constants={}
    for gas in GASES:
        found=_properties(physical[gas])
        attrs={canonical[item[1].lower()]:item[2] for item in found}
        if _properties(chemical[gas]) or len(found)!=3 or attrs.keys()!=set(_PROPERTIES):
            raise ValueError(f'Gas {gas} must have one complete physical property triplet')
        values={key:float(v) for key,v in attrs.items()}
        if (not all(math.isfinite(v) for v in values.values())
                or min(values['T_c'],values['P_c'])<=0.):
            raise ValueError(f'Invalid critical properties for {gas}')
        constants[gas]={key:attrs[key] for key in _PROPERTIES}
        deck.extend(chemical[gas])
        deck.extend(f' -{key} {attrs[key]}' for key in _PROPERTIES)
    return '\n'.join([*deck,'END','']),constants


def pr_overlay():
    td,td_hash=database('thermoddem_v1_10')
    ref,ref_hash=database('phreeqc_dat')
    deck,constants=overlay_from_text(td.read_text(encoding='latin1'),ref.read_text(encoding='latin1'))
    return deck,constants,td_hash,ref_hash


def fingerprint(deck):
    return sha256(deck.encode('ascii')).hexdigest()


def require_compatible(configuration, overlay_sha):
    if configuration.get('gas_overlay_sha256')!=overlay_sha:
        raise ValueError(REQUALIFY)
