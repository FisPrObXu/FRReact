"""Read unambiguous mineral formulae from the selected registered database."""
from functools import lru_cache
import math
import re
from .fluids import database

_NAME=re.compile(r'^[A-Za-z0-9_()+.:-]+$')
_TERM=re.compile(r'[A-Z][a-z]?|[0-9]+(?:\.[0-9]+)?|[()]')


def stoichiometry(formula):
    if ':' in formula:
        combined = {}
        for part in formula.split(':'):
            match = re.fullmatch(r'([0-9]*(?:\.[0-9]+)?)(.+)', part)
            if not match:
                raise ValueError('invalid hydrated phase formula')
            multiplier, segment = match.groups()
            for element, number in stoichiometry(segment).items():
                combined[element] = combined.get(element, 0.) + float(multiplier or 1)*number
        return combined
    formula = re.sub(r'\([sg]\)$', '', formula)
    tokens=_TERM.findall(formula)
    if ''.join(tokens)!=formula:raise ValueError('formula uses an unsupported database notation')
    i=0
    def sequence(depth=0):
        nonlocal i
        units={}
        while i<len(tokens) and tokens[i]!=')':
            word=tokens[i];i+=1
            if word=='(':
                if depth>12:raise ValueError('formula is too deeply nested')
                terms=sequence(depth+1)
                if i>=len(tokens) or tokens[i]!=')':raise ValueError('unclosed mineral group')
                i+=1
            elif word[0].isupper():terms={word:1.}
            else:raise ValueError('invalid formula term')
            n=1.
            if i<len(tokens) and tokens[i][0].isdigit():n=float(tokens[i]);i+=1
            for k,v in terms.items():units[k]=units.get(k,0.)+n*v
        return units
    ans=sequence()
    if i!=len(tokens) or not ans:raise ValueError('malformed formula')
    return ans


@lru_cache(maxsize=8)
def _catalog(path,sha):
    active=False; result={}; previous=None; phase=None
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line=line.split('#',1)[0].strip()
        if not line:continue
        if line=='PHASES':active=True;continue
        if not active:continue
        if line in {'EXCHANGE_MASTER_SPECIES','EXCHANGE_SPECIES','SURFACE_MASTER_SPECIES','SURFACE_SPECIES',
                    'SOLUTION_MASTER_SPECIES','SOLUTION_SPECIES','RATES','END','NAMED_EXPRESSIONS','PITZER','SIT','ISOTOPES','CALCULATE_VALUES'}:
            break
        if '=' in line and previous is not None:
            f=line.split('=',1)[0].strip().split()[0]
            phase=None
            try:
                state='fluid' if any(name.lower().endswith(('(g)','(l)','(aq)')) for name in (f,previous)) else 'solid'
                phase=result[previous]=dict(formula=f,elements=stoichiometry(f),state=state)
            except ValueError:
                pass
            previous=None
        elif _NAME.fullmatch(line) and line[0]!='-':
            previous=line
            phase=None
        elif phase is not None:
            parts=line.lower().split()
            if parts[0] in ('-t_c','-p_c','-omega'):
                phase['state']='fluid'
            if parts[0]=='-vm' and len(parts) in (2,3):
                try:
                    factor={'cm3/mol':1.,'dm3/mol':1e3,'m3/mol':1e6}[parts[2] if len(parts)==3 else 'cm3/mol']
                    volume=float(parts[1])*factor
                except (ValueError,KeyError):
                    continue
                if math.isfinite(volume) and volume>0:
                    phase['molar_volume_cm3_mol']=volume
    return result


def catalog(db):
    path,sha=database(db)
    return _catalog(path,sha)
