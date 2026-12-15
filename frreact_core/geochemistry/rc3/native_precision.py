"""Validate and supplement the decimal precision of native solution dumps."""
import re
import numpy as np
import math

def half_decimal_quantum(value,digits):
    if not value:raise ValueError("zero requires an absolute format specification")
    return .5*10.**(math.floor(math.log10(abs(value)))-digits+1)

FIELDS=('-total_h','-total_o','-mass_water','-soln_vol')
HEADER=re.compile(r'^\s*SOLUTION_RAW\s+(\d+)')
ACTIVITIES={'C(-4)':'CH4','C(2)':'CO','C(4)':'HCO3-','Ca':'Ca+2',
            'Cl(-1)':'Cl-','Cl(1)':'ClO-','Cl(3)':'ClO2-','Cl(4)':'ClO2','Cl(5)':'ClO3-','Cl(7)':'ClO4-',
            'E':'e-','H(0)':'H2','Na':'Na+','O(0)':'O2'}
EXTRA=dict((('-totals',k),f'TOTMOLE("{k}")') for k in ('C','Ca','Na','Cl'))
EXTRA.update({('-activities',k):f'LA("{v}")' for k,v in ACTIVITIES.items()})
EXTRA.update({('',k):v for k,v in {'-pH':'-LA("H+")','-pe':'-LA("e-")','-cb':'CHARGE_BALANCE',
             '-mu':'MU','-ah2o':'ACT("H2O")','-total_alkalinity':'ALK*TOT("water")'}.items()})
BLOCK=re.compile(r'^\s*[A-Z][A-Z_]+\s+')


def validate_precision_scenario(scenario, phases, components):
    enabled=scenario.get('native_precision_checkpoint',False)
    if type(enabled) is not bool:
        raise ValueError('native_precision_checkpoint must be boolean')
    if enabled and (scenario.get('equilibrium_initialization')!='project_t0' or
            scenario['database_id']!='thermoddem_v1_10' or not set(phases)<={'Calcite'} or
            not set(components)<={'H2O','H','O','Charge','C','Ca','Cl','Na'}):
        raise ValueError('native-precision checkpoint currently requires the tested Thermoddem Calcite explicit-water model')
    return enabled


def supplement(raw, values):
    """Restore total H/O and solvent mass, with native solution volume if supplied."""
    values=np.asarray(values,float)
    if values.ndim!=2 or values.shape[1] not in (3,4) or not np.isfinite(values).all():
        raise ValueError('invalid native solution precision arrays')
    fields=FIELDS[:values.shape[1]]
    out=[]; cell=None; completed={}; logs={k:0. for k in fields}
    for line in raw.decode().splitlines(keepends=True):
        if m:=HEADER.match(line):
            cell=int(m[1]); completed.setdefault(cell,set())
        elif BLOCK.match(line):cell=None
        words=line.split()
        if cell is not None and words and words[0] in fields:
            key=words[0]
            if not 0<=cell<len(values):
                raise ValueError('native solution index is outside the frozen precision payload')
            val=float(values[cell,fields.index(key)]); prev=float(words[1])
            if not np.isfinite(val):raise ValueError('nonfinite engine scalar')
            diff=abs(prev-val)
            if prev==0 and diff!=0 or prev and diff>1.01*half_decimal_quantum(prev,14):
                raise ValueError(f'{key} disagrees with serialized native value: {prev} vs {val}')
            logs[key]=max(logs[key],diff);completed[cell].add(key)
            line=line.replace(words[1],format(val,'.17g'),1)
        out.append(line)
    if set(completed)!=set(range(len(values))) or any(x!=set(fields) for x in completed.values()):
        raise ValueError('native rows differ from graph cells')
    return ''.join(out),logs


def supplement_extra(raw,values):
    out=[]; cell=None; section=''; errors={}; unmatched={}; replaced=0
    for line in raw.splitlines(keepends=True):
        if m:=HEADER.match(line):cell=int(m[1]);section=''
        elif BLOCK.match(line):cell=None;section=''
        words=line.split()
        if cell is not None and words:
            # Option headings delimit the following pairs.
            if words[0].startswith('-'):
                section=words[0] if len(words)==1 else ''
            key=(section,words[0])
            if key in EXTRA and len(words)==2:
                val=float(values[cell,list(EXTRA).index(key)]); prev=float(words[1]);diff=abs(prev-val)
                if np.isfinite(val) and (diff==0 or prev and diff<=1.01*half_decimal_quantum(prev,14)):
                    errors[str(key)]=max(errors.get(str(key),0.),diff)
                    line=line.replace(words[1],format(val,'.17g'),1);replaced+=1
                else:unmatched[str(key)]=unmatched.get(str(key),0)+1
        out.append(line)
    return ''.join(out),dict(replaced_count=replaced,maximum_decimal_difference=errors,unmatched_counts=unmatched)


