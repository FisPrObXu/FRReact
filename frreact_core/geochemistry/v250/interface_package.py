"""Portable static SEM material inputs and immutable dual-water recovery points."""

from dataclasses import replace
from hashlib import file_digest, sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geochemistry.rc3.fluids import database
from geochemistry.rc3.phases import catalog

from . import interface_checkpoint, mineral_basis
from .class_material import MaterialState
from .ct_throats import Aperture, Placement
from .interface_routing import MobileRouting, require_transport_policy
from .runtime_archive import CheckpointArchive, open_indexed_state
from .runtime_checkpoint import _copy_artifact, _fsync_dir, _write_bytes, json_bytes, verified_bytes


SCHEMA = 'frreact.interface-package/1'
EXTENDED_SCHEMA = 'frreact.interface-package/2'
CONTEXT = ('parent_ref','grid','config','components','aliases','recipes','database','feed','temperature',
           'target','charges','physical','stage_windows')
OPTIONAL_CONTEXT = ('matched_grid','target_inlet_m3_s','transport_solver','transport_substeps','diffusivity_m2_s',
                    'mobile_routing_policy','mobile_transport_policy','fast_exchange','storage_boundary',
                    'continuation_origin')


def _static_identity(data, database_sha256):
    material = data['materials']
    return dict(source_parent_sha256=data['parent_ref'], ct_mask_sha256=data['grid']['class_mask_sha256'],
                config_sha256=sha256(json_bytes(data['config'])).hexdigest(),
                components=list(data['components']), classes=list(material.ids), phases=list(material.phases),
                database_sha256=database_sha256)


def _require_packaged_dependencies(model):
    if 'prescribed_coarse_transport' in model:
        raise ValueError('This interface package cannot restore the prescribed coarse face trajectory. '
                         'Use the original native run with its verified coarse flux results.')


def _match_context(data, model):
    require_transport_policy(data.get('mobile_transport_policy'),data.get('mobile_routing'))
    for name in ('matched_grid','transport_solver','mobile_routing_policy','mobile_transport_policy',
                 'fast_exchange','storage_boundary','continuation_origin'):
        if data.get(name) != model.get(name):
            raise ValueError(f'Packaged numerics differ from the accepted {name}')
    if data.get('target_inlet_m3_s') != model.get('matched_grid',{}).get('target_inlet_m3_s'):
        raise ValueError('Packaged supply differs from the accepted fixed total discharge')
    if 'transport_substeps' in data and data['transport_substeps'] != model['transport_substeps']:
        raise ValueError('Packaged transport substeps differ from the accepted checkpoint')
    interface = model['interface_settings']
    if 'diffusivity_m2_s' in data and data['diffusivity_m2_s'] != interface['diffusivity_m2_s']:
        raise ValueError('Packaged interface exchange differs from the accepted checkpoint')
    schedule = [dict(fluid=data['feed'],start_s=window['start_s'],end_s=window['end_s'])
                for window in data['stage_windows']]
    if schedule != model['schedule']:
        raise ValueError('Packaged windows do not match the accepted physical schedule')
    throat = None if 'ct_throat' not in data else data['ct_throat'].identity(data['materials'])
    routing = None if 'mobile_routing' not in data else data['mobile_routing'].identity()
    if throat != model.get('ct_throat') or routing != model.get('mobile_routing'):
        raise ValueError('Packaged CT ports or shared mobile routing differ from the accepted model')


def _throat_arrays(placement):
    aperture = placement.aperture
    pairs = {f'port_{axis}_{i}':value for axis,row in enumerate(aperture.ports) for i,value in enumerate(row)}
    return pairs | dict(through_count=aperture.through_count,throat_count=aperture.throat_count,
                        body_count=aperture.body_count,capacity_m3=placement.capacity_m3)


def _throat_model(data, model, arrays):
    shape = tuple(data['grid']['shape_zyx'])
    target = data['materials'].ids.index(model['class_id'])
    phases = tuple(data['materials'].phases.index(name) for name in model['phases'])
    ports = tuple(tuple(arrays[f'port_{axis}_{i}'] for i in range(7)) for axis in range(3))
    aperture = Aperture(shape,target,arrays['through_count'],arrays['throat_count'],arrays['body_count'],ports,model['policy'])
    return Placement(aperture,arrays['capacity_m3'],phases,np.asarray(model['molar_volume_m3']))


def preserve(data, checkpoints, destination, *, archive_index=None):
    """Copy the retained pair and static model as one independently verified package."""
    return preserve_states(data,checkpoints.retained(),destination,archive_index=archive_index)


def preserve_states(data, states, destination, *, archive_index=None):
    """Package the supplied native states in newest-first order."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    database_path, database_sha = database(data['database'])
    if not states:
        raise ValueError('An interface package needs an accepted recovery point')
    known = _static_identity(data,database_sha)
    model = states[0].manifest['metadata']['model']
    _require_packaged_dependencies(model)
    scope = interface_checkpoint.SHARED_SCHEMA if 'mobile_routing' in model else interface_checkpoint.SCHEMA
    extended = scope == interface_checkpoint.SHARED_SCHEMA or any(key in model for key in (
        'ct_throat','matched_grid','fast_exchange','storage_boundary','continuation_origin')) or archive_index is not None
    for state in states:
        header = state.manifest['metadata']
        if (header['scope'] != scope or header['model'] != model
                or any(model[key] != value for key,value in known.items())):
            raise ValueError('Registered static inputs differ from the accepted interface model')
    phase_db = catalog(data['database'])
    phases = {data['aliases'][name]:dict(elements=phase_db[data['aliases'][name]]['elements'])
              for name in data['materials'].phases}
    settings = {key:data[key] for key in CONTEXT if key in data or key != 'physical'} | dict(phase_catalog=phases)
    groups = dict(source=data['source'], parent=data['parent'], material=data['materials'].snapshot(),
                  vectors=data['vectors'])
    if extended:
        _match_context(data,model)
        settings.update({key:data[key] for key in OPTIONAL_CONTEXT if key in data})
        if 'ct_throat' in data:
            groups['throat'] = _throat_arrays(data['ct_throat'])
        if 'mobile_routing' in data:
            groups['routing'] = dict(owners=data['mobile_routing'].owners)
    packed = {f'{group}--{name}':array for group,values in groups.items() for name,array in values.items()}
    if any(np.asarray(a).dtype.hasobject for a in packed.values()):
        raise ValueError('Portable input arrays cannot contain arbitrary objects')

    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.frreact-interface-package-',dir=destination.parent) as workspace:
        staging = Path(workspace)/'package'
        staging.mkdir()
        context = json_bytes(settings)
        _write_bytes(staging/'model.json',context)
        with (staging/'arrays.npz').open('x+b') as stream:
            np.savez_compressed(stream,wall_area_m2=data['area'],**packed)
            stream.flush()
            os.fsync(stream.fileno())
            stream.seek(0)
            arrays_sha = file_digest(stream,'sha256').hexdigest()
        _copy_artifact(staging/'database.dat',database_path,database_sha)
        files = {'model.json':sha256(context).hexdigest(),'arrays.npz':arrays_sha,'database.dat':database_sha}
        locator = None
        if archive_index is not None:
            locator = staging/'archive-index.json'
            content = Path(archive_index).read_bytes()
            _write_bytes(locator,content)
            files[locator.name] = sha256(content).hexdigest()
        archive = CheckpointArchive(staging/'states')
        members = []
        for state in reversed(states):
            copy = (archive.preserve(state) if locator is None else
                    open_indexed_state(locator,identifier=state.manifest['id'],model=model))
            if copy.manifest!=state.manifest:
                raise ValueError('The archive locator differs from the active accepted state')
            members.append(dict(id=copy.manifest['id'], clock_s=copy.manifest['clock_s'],
                                sha256=sha256(json_bytes(copy.manifest)).hexdigest()))
        index = dict(schema=EXTENDED_SCHEMA if extended else SCHEMA,model=model,stages=members,files=files)
        _write_bytes(staging/'package.json',json_bytes(index))
        load(staging)
        _fsync_dir(staging)
        staging.rename(destination)
        _fsync_dir(destination.parent)
    return index


def _member(directory, name):
    path = directory/name
    if path.resolve() != path:
        raise ValueError(f'Package member {name} resolves outside its declared location')
    return path


def load(directory):
    """Rebuild the immutable native-assembly context using only packaged files."""
    directory = Path(directory).resolve()
    index = json.loads(_member(directory,'package.json').read_bytes())
    base_files = {'model.json','arrays.npz','database.dat'}
    if (index.get('schema') not in (SCHEMA,EXTENDED_SCHEMA)
            or set(index.get('files',{})) not in (base_files,base_files | {'archive-index.json'})):
        raise ValueError('Unknown or incomplete interface model package')
    if index['schema']==SCHEMA and any(key in index['model'] for key in ('fast_exchange','storage_boundary','continuation_origin')):
        raise ValueError('These native boundary or chemistry controls require the extended package')
    _require_packaged_dependencies(index['model'])
    files = index['files']
    if 'archive-index.json' in files:
        if index['schema']!=EXTENDED_SCHEMA:
            raise ValueError('An external archive locator requires the extended package')
        verified_bytes(_member(directory,'archive-index.json'),files['archive-index.json'])
    data = json.loads(verified_bytes(_member(directory,'model.json'),files['model.json']))
    database_path = _member(directory,'database.dat')
    with database_path.open('rb') as stream:
        if file_digest(stream,'sha256').hexdigest() != files['database.dat']:
            raise ValueError('Packaged thermodynamic database differs from its identity')
    data['database_override'] = (database_path, files['database.dat'])
    with np.load(BytesIO(verified_bytes(_member(directory,'arrays.npz'),files['arrays.npz'])),allow_pickle=False) as z:
        groups = {name:{} for name in ('source','parent','material','vectors','throat','routing')}
        data['area'] = z['wall_area_m2']
        for name in z.files:
            if name != 'wall_area_m2':
                group, key = name.split('--',1)
                groups[group][key] = z[name]
    data.update({name:groups[name] for name in ('source','parent','vectors')})
    material = MaterialState.create(data['source'],data['config'],mineral_basis.from_metadata(data['grid']))
    snapshot = groups['material']
    if 'matched_grid' in index['model']:
        # The matched study sums fine-cell material properties on the coarse
        # grid. Keep those exact sums after checking the same static identity
        # tolerance used when the study was prepared.
        fields = dict(volume='class_volume_m3',initial_pore='class_initial_pore_m3',
                      initial_stock='class_initial_stock_mol',fixed_stock='class_fixed_stock_mol',
                      contact='class_contact_m3')
        mapped = {name:snapshot[key] for name,key in fields.items()}
        for name,values in mapped.items():
            reference = getattr(material,name)
            if (values.shape!=reference.shape or np.any(values<0.)
                    or not np.allclose(values,reference,rtol=3e-12,atol=1e-28)):
                raise ValueError(f'Packaged matched-grid material identity differs: {name}')
        material = replace(material,**mapped)
    material.restore(snapshot,snapshot['class_stock_mol'].sum(axis=1))
    data['materials'] = material
    data['components'] = tuple(data['components'])
    known = _static_identity(data,files['database.dat'])
    if any(index['model'][name] != value for name,value in known.items()):
        raise ValueError('Package static data do not agree with the accepted model identity')
    if index['schema'] == EXTENDED_SCHEMA:
        if 'ct_throat' in index['model']:
            data['ct_throat'] = _throat_model(data,index['model']['ct_throat'],groups['throat'])
        if 'mobile_routing' in index['model']:
            data['mobile_routing'] = MobileRouting(groups['routing']['owners'])
        _match_context(data,index['model'])
    return index, data


def open_state(directory, index, clock_s):
    root = Path(directory).resolve()
    matches = [row for row in index['stages'] if row['clock_s'] == clock_s]
    if not matches and math.isfinite(clock_s):
        matches = [row for row in index['stages']
                   if abs(row['clock_s']-clock_s) <= max(math.ulp(row['clock_s']),math.ulp(clock_s))]
    if not matches and 'archive-index.json' in index['files']:
        locator = _member(root,'archive-index.json')
        verified_bytes(locator,index['files']['archive-index.json'])
        return open_indexed_state(locator,clock_s=clock_s,model=index['model'])
    if len(matches) != 1:
        raise ValueError('Requested clock does not identify a unique packaged checkpoint')
    ref = matches[0]
    if 'archive-index.json' in index['files']:
        locator = _member(root,'archive-index.json')
        verified_bytes(locator,index['files']['archive-index.json'])
        state = open_indexed_state(locator,identifier=ref['id'],model=index['model'])
        if (sha256(json_bytes(state.manifest)).hexdigest()!=ref['sha256']
                or state.manifest['clock_s']!=ref['clock_s']):
            raise ValueError('The linked archive state differs from the packaged checkpoint reference')
        return state
    archive = CheckpointArchive(_member(root,'states'))
    location = _member(archive.store.root,archive.store._directory(ref).name)
    if any(p.is_symlink() for p in location.iterdir()):
        raise ValueError('Portable accepted states require local package members')
    state = archive.open(ref['id'])
    if (sha256(json_bytes(state.manifest)).hexdigest() != ref['sha256']
            or state.manifest['metadata']['model'] != index['model']
            or state.manifest['clock_s'] != ref['clock_s']):
        raise ValueError('Package archive is inconsistent with its stage index')
    state.verify()
    return state
