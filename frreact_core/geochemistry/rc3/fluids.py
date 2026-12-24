"""Construct explicit independent aqueous endmembers and query the loaded engine."""
from pathlib import Path
import json
import math
import re
import numpy as np
from solver_build_identity import digest
from .raw_totals import normalize_native_input
from .database_input import phreeqc_database

ASSETS=Path(__file__).resolve().parents[1]/'runtime_assets'
ATM_PA=101325.
DIC_TOTALS=('C(4)','C(+4)')
TOTAL_ID=re.compile(r'^[A-Z][a-z]?(?:\([+-]?[0-9]+(?:\.[0-9]+)?\))?$')


def database(database_id):
    entries=json.loads((ASSETS/'database_registry.json').read_text())['databases']
    record=next((r for r in entries if r['database_id']==database_id),None)
    if record is None:raise ValueError('unknown registered database')
    root=ASSETS/'databases'
    path=(root/database_id/record['sha256']/record['filename']).resolve()
    if root.resolve() not in path.parents or digest(path)!=record['sha256']:raise ValueError('database hash mismatch')
    return path,record['sha256']


def database_binding(database_id, override):
    if override is None:
        return database(database_id)
    path, expected = override
    path = Path(path)
    if digest(path)!=expected:
        raise ValueError('derived database checksum mismatch')
    return path,expected


def master_species(path):
    """Input grammar and mass units only. Transport components come from RM."""
    active=False; table={}; dic_labels=set()
    for line in path.read_text(encoding='utf-8-sig',errors='strict').splitlines():
        fields=line.split('#',1)[0].split()
        if not fields:continue
        if fields[0]=='SOLUTION_MASTER_SPECIES':
            active=True;continue
        if not active:continue
        if fields[0].isupper() and '_' in fields[0]:break
        if fields[0] in DIC_TOTALS and len(fields)>=4:
            dic_labels.add(fields[0])
        if not TOTAL_ID.fullmatch(fields[0]) or len(fields)<5:continue
        if fields[0].split('(')[0] in ('H','O','E'):continue
        try: mass=float(fields[-1])
        except ValueError:continue
        if mass>0:table[fields[0]]=mass
    # Some libraries specify the species-formula column for the secondary
    # carbon master but no elemental weight column. Our mg/L basis is as C.
    if 'C' in table:
        for label in dic_labels:
            table.setdefault(label,table['C'])
    if not table:raise ValueError('no usable solution master components')
    return table


def number(value,label,minimum=None):
    x=float(value)
    if not math.isfinite(x) or minimum is not None and x<minimum:raise ValueError('invalid '+label)
    return x


def solution_block(recipe,index,master):
    if 'prepared_solution_raw' in recipe:
        from hashlib import sha256
        from geochemistry.v200.aqueous_preparation import dissolved, raw_state

        body=recipe['prepared_solution_raw']
        state=raw_state(body)
        digest=sha256(body.encode()).hexdigest()
        def declared_totals(*, base_only=False):
            return {name:value/state['soln_vol'] for name,value in dissolved(state,base_only=base_only).items()
                    if name not in ('H','O') and value>0}

        public=declared_totals()
        declared=recipe.get('analytical_component_totals')
        # Previously exported recipes exposed only the original base list.
        # The checksum still binds every additional constituent in the RAW.
        totals_match=declared==public or declared==declared_totals(base_only=True)
        if (digest!=recipe.get('prepared_solution_sha256') or recipe.get('charge_balance_component') is not None
                or recipe.get('solution_units')!='mol/L' or not totals_match
                or abs(state['pressure']*ATM_PA-recipe['absolute_pressure_Pa'])>1e-7
                or any(state[k]!=recipe.get(r) for k,r in
                       [('temp','temperature_C'),('pH','pH'),('pe','pe'),('density','density_kg_L')])):
            raise ValueError('配方编辑后须重新生成原生配液及其守恒快照')
        return f'SOLUTION_RAW {index}\n'+body, {
            key:dict(input_value=value,input_unit='mol/L',mol_L=value) for key,value in public.items()}
    temps=number(recipe['temperature_C'],'temperature',-273.149)
    pressure=number(recipe['absolute_pressure_Pa'],'absolute pressure',1e-9)
    ph=number(recipe['pH'],'pH'); pe=number(recipe['pe'],'pe')
    units=recipe['solution_units']
    if units not in ('mol/L','mg/L'):raise ValueError('analytical totals units must be mol/L or mg/L')
    normalized={}; conversions={}
    for key,amount in recipe['analytical_component_totals'].items():
        if key not in master:raise ValueError(f'not a database analytical total: {key}')
        val=number(amount,key,0.)
        factor=1. if units=='mol/L' else 1e-3/master[key]
        normalized[key]=val*factor
        conversions[key]={'input_value':val,'input_unit':units,'mol_L':normalized[key],'element_mass_g_mol':master[key]}
    if recipe.get('DIC_mol_L') is not None:
        if any(k in normalized for k in ('C',*DIC_TOTALS)):raise ValueError('DIC duplicates submitted inorganic carbon')
        source=next((label for label in DIC_TOTALS if label in master),None)
        if source is None:raise ValueError('database lacks inorganic carbon')
        normalized[source]=number(recipe['DIC_mol_L'],'DIC',0.)
    if recipe.get('alkalinity_eq_L') is not None:
        normalized['Alkalinity']=number(recipe['alkalinity_eq_L'],'alkalinity')
    charge=recipe.get('charge_balance_component')
    if charge is not None and charge not in set(normalized)|{'pH'}:raise ValueError('charge-balance component was not entered')
    text=[f'SOLUTION {index}',f' temp {temps:.17g}',f' pressure {pressure/ATM_PA:.17g}',
          f' pH {ph:.17g}'+(' charge' if charge=='pH' else ''),f' pe {pe:.17g}',' units mol/L']
    for k,v in sorted(normalized.items()):text.append(f' {k} {v:.17g}'+(' charge' if k==charge else ''))
    if recipe.get('density_kg_L') is not None:text.append(f" density {number(recipe['density_kg_L'],'density',1e-12):.17g}")
    return '\n'.join(text)+'\n',conversions


def bind_recipes(database_id, recipes, *, component_h2o=False, database_override=None, preserve_native=False):
    """Return global RM component order and per-fluid equilibrated aqueous totals.

    Load all recipes together so no later inlet loses a component missing from
    the initial porewater. IDs stay separate in InitialPhreeqc; no mapping.
    """
    import phreeqcrm
    rows=list(recipes)
    if not rows:raise ValueError('need at least one fluid recipe')
    ids=[r['recipe_id'] for r in rows]
    if len(set(ids))!=len(ids) or any(r['database_id']!=database_id for r in rows):raise ValueError('recipe identity/database mismatch')
    path,sha=database_binding(database_id,database_override); weights=master_species(path)
    blocks,converted=zip(*(solution_block(row,i,weights) for i,row in enumerate(rows,1)),strict=True)
    engine=phreeqcrm.PhreeqcRM(len(rows),1)
    def check(rc,op):
        if rc not in (None,0):raise ValueError(f'{op}: {engine.GetErrorString()} (rc={rc})')
    engine.SetErrorHandlerMode(0)
    check(engine.SetComponentH2O(bool(component_h2o)),'component convention')
    with phreeqc_database(path) as loadable:
        check(engine.LoadDatabase(str(loadable)),'LoadDatabase')
    output='SELECTED_OUTPUT 1\n -reset false\n -high_precision true\n -pH true\n -charge_balance true\n -percent_error true\n'
    deck=''.join(blocks)+output+'END\n'
    check(engine.RunString(True,True,False,normalize_native_input(deck)),'aqueous recipe input')
    check(engine.RunString(True,False,True,'DELETE\n -all\nEND\n'),'initialize workers')
    n=engine.FindComponents(); component=list(engine.GetComponents())
    if n!=len(component):raise ValueError('FindComponents count mismatch')
    for name,value in {
        'SetUnitsSolution':2,'UseSolutionDensityVolume':False,'SetSelectedOutputOn':True,
        'SetRepresentativeVolume':np.ones(len(rows)),'SetPorosity':np.ones(len(rows)),
        'SetSaturationUser':np.ones(len(rows)),
        'SetTemperature':np.array([float(x['temperature_C']) for x in rows]),
        'SetPressure':np.array([float(x['absolute_pressure_Pa'])/ATM_PA for x in rows]),
        'SetDensityUser':np.array([float(x.get('density_kg_L') or 1.) for x in rows]),
    }.items():check(getattr(engine,name)(value),name)
    ic=np.full((7,len(rows)),-1,np.int32);ic[0]=np.arange(1,len(rows)+1)
    check(engine.InitialPhreeqc2Module(ic.ravel()),'map initial recipe')
    if not preserve_native:
        check(engine.RunCells(),'speciate recipes')
    value=np.asarray(engine.GetConcentrations()).reshape(n,len(rows))
    if not preserve_native:
        headings=list(engine.GetSelectedOutputHeadings()); head=np.asarray(engine.GetSelectedOutput()).reshape(len(headings),len(rows))
    results={}
    for i,row in enumerate(rows):
        if preserve_native:
            from geochemistry.v200.aqueous_preparation import raw_state
            solution=raw_state(row['prepared_solution_raw'])
            values={'pH':solution['pH'],'charge(eq)':solution['cb'],'ionic_strength_mol_kgw':solution['mu']}
        else:
            values=dict(zip(headings,head[:,i].tolist(),strict=True))
        results[ids[i]]=dict(submitted=row,concentration_mol_L=dict(zip(component,value[:,i].tolist(),strict=True)),
                 selected=values,charge_balance_residual_mol=float(values['charge(eq)']),conversion=converted[i])
    engine.CloseFiles()
    return dict(database_id=database_id,database_sha256=sha,transport_components=component,recipes=results,phreeqc_input=deck)
