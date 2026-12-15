"""Save a complete set of independent project-defined chemistry inputs."""
import hashlib
import json
import re
from pathlib import Path
from project_results.store import _path_lock, _write_json

LAYERS=('hydraulic_domains','reactive_materials','mineral_assemblages','fluid_recipes','boundary_schedule')
ROLES={'INITIAL_POREWATER','INLET_FLUID','PULSE_FLUID','MIXING_ENDMEMBER'}



def override_assemblages(row):
    legacy='assemblage_id' in row
    if legacy==('assemblage_ids' in row):
        raise ValueError('choose one override assemblage ID representation')
    keys=[row['assemblage_id']] if legacy else row['assemblage_ids']
    if not isinstance(keys,list) or not keys or any(not isinstance(k,str) or not k for k in keys) or len(set(keys))!=len(keys):
        raise ValueError('override assemblages must be distinct named IDs')
    return tuple(keys)

def _check(bundle):
    if set(bundle)!=set(LAYERS)|{'scenario'}:raise ValueError('expected five layers and one scenario')
    meta=bundle['scenario']
    if meta['classification'] not in ('TEST_ONLY','ASSUMED_SCENARIO'):raise ValueError('user inputs cannot assign validation status')
    if meta['chemistry_grid_target'] not in (4,8,16):raise ValueError('target must be 4, 8 or 16')
    if not meta['transport_run_id'] or not meta['database_id']:raise ValueError('frozen transport run and database required')
    def index(rows,key):
        ids=[row[key] for row in rows]
        if len(ids)!=len(set(ids)): raise ValueError('duplicate '+key)
        return dict(zip(ids,rows,strict=True))
    recipes=index(bundle['fluid_recipes'],'recipe_id')
    assemblies=index(bundle['mineral_assemblages'],'assemblage_id')
    domains=index(bundle['hydraulic_domains'],'domain_id')
    for recipe in recipes.values():
        if recipe['recipe_type'] not in ROLES or recipe['database_id']!=meta['database_id']:raise ValueError('invalid recipe role or database')
    defaults=bundle['reactive_materials']['domain_defaults']
    for k,v in defaults.items():
        if int(k) not in domains or v not in assemblies:raise ValueError('unknown default domain or assemblage')
    for layer in bundle['reactive_materials']['spatial_overrides']:
        if not all(k in assemblies for k in override_assemblages(layer)):raise ValueError('unknown override assemblage')
    for k,v in meta['initial_porewater'].items():
        if int(k) not in domains or v not in recipes or recipes[v]['recipe_type']!='INITIAL_POREWATER':raise ValueError('invalid initial porewater assignment')
    schedule=bundle['boundary_schedule']
    for side,periods in schedule.items():
        if side not in {a+'_'+b for a in 'xyz' for b in ('low','high')}:raise ValueError('invalid boundary face')
        stop=0.
        for segment in periods:
            start,end=(float(segment[k]) for k in ('start_s','end_s'))
            if not (0<=stop<=start<end<float('inf')):raise ValueError('invalid or overlapping boundary interval')
            stop=end
            if segment['recipe_id'] not in recipes or recipes[segment['recipe_id']]['recipe_type'] not in ('INLET_FLUID','PULSE_FLUID','MIXING_ENDMEMBER'):raise ValueError('invalid boundary recipe')


def _sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def _config_dir(project):
    root=Path(project).resolve()
    folder=(root/'settings/geochemistry').resolve()
    if not folder.is_relative_to(root):raise ValueError('scenario folder is not project owned')
    return folder


def _revision_path(d, revision):
    if not isinstance(revision,str) or not re.fullmatch(r'[0-9a-f]{64}',revision):
        raise ValueError('invalid scenario revision')
    p=(d/'revisions'/f'{revision}.json').resolve()
    if not p.is_relative_to(d):raise ValueError('scenario revision is not project owned')
    return p


def _canonical(bundle):
    meta={k:v for k,v in bundle['scenario'].items() if k not in ('schema','layer_hashes','revision')}
    return {n:bundle[n] for n in LAYERS}|{'scenario':meta}


def _persist_revision(d, bundle):
    snapshot=_canonical(bundle); revision=_sha(snapshot); p=_revision_path(d,revision)
    if p.is_file():
        if _sha(json.loads(p.read_text(encoding='utf-8')))!=revision:raise ValueError('stored scenario revision is corrupt')
    else:_write_json(p,snapshot)
    return dict(snapshot['scenario'],schema='ctpro-rc3-scenario/2',revision=revision,
                layer_hashes={n:_sha(snapshot[n]) for n in LAYERS})


def save(project, bundle):
    _check(bundle)
    d=_config_dir(project)
    d.mkdir(parents=True,exist_ok=True)
    head=d/'scenario.json'
    with _path_lock(head):
        if head.is_file():
            current=json.loads(head.read_text(encoding='utf-8'))
            if current.get('schema')=='ctpro-rc3-scenario/1':
                legacy={n:json.loads((d/(n+'.json')).read_text(encoding='utf-8')) for n in LAYERS}
                if current['layer_hashes']!={n:_sha(legacy[n]) for n in LAYERS}:
                    raise ValueError('cannot migrate inconsistent legacy scenario')
                _write_json(head,_persist_revision(d,legacy|{'scenario':current}))
        new=_persist_revision(d,bundle)
        # Stable names remain human-readable projections. Publication is
        # atomic at the head: a failed projection cannot change load().
        for name in LAYERS:_write_json(d/(name+'.json'),bundle[name])
        _write_json(head,new)


def load(project):
    d=_config_dir(project); head=d/'scenario.json'
    with _path_lock(head):
        meta=json.loads(head.read_text(encoding='utf-8'))
        if meta.get('schema')=='ctpro-rc3-scenario/2':
            rev=meta['revision']; snapshot=json.loads(_revision_path(d,rev).read_text(encoding='utf-8'))
            if _sha(snapshot)!=rev or snapshot['scenario']!={k:v for k,v in meta.items() if k not in ('schema','layer_hashes','revision')}:
                raise ValueError('scenario revision checksum or head metadata mismatch')
            layers={n:snapshot[n] for n in LAYERS}
        elif meta.get('schema')=='ctpro-rc3-scenario/1':
            layers={n:json.loads((d/(n+'.json')).read_text(encoding='utf-8')) for n in LAYERS}
        else:raise ValueError('unknown saved scenario schema')
        if meta['layer_hashes']!={n:_sha(layers[n]) for n in LAYERS}:raise ValueError('scenario layers differ from saved revision')
    result=dict(layers,scenario=meta);_check(result)
    return result
