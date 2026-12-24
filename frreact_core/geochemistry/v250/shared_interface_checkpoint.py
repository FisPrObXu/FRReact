"""Native restart for the sealed shared-mobile interface qualification."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geochemistry.rc3.fluids import ATM_PA

from .class_native_readback import _reactors
from .class_precipitation import Limits
from .interface_checkpoint import _npz
from .interface_domains import SharedMobileLayout
from .partitioned_reaction import ReactionWorker
from .runtime_checkpoint import RollingStore
from project_results.store import _write_json

SCHEMA = 'frreact.shared-interface-local/1'


def verify_topology(topology, film_pressure, solvent):
    """Verify the sealed pressure graph and its alignment with native film rows."""
    pressure = np.asarray(topology['pressure_Pa'])
    a,b = (np.asarray(topology[key]) for key in ('edges_from','edges_to'))
    conductance,transfer = (np.asarray(topology[key]) for key in
                            ('conductance_m3_s_Pa','internal_water_transfer_kg'))
    if (pressure.ndim!=1 or not np.all(np.isfinite(pressure)&(pressure>0.))
            or not np.array_equal(pressure,film_pressure)):
        raise ValueError('Pressure nodes disagree with the ordered native film rows')
    if (a.ndim!=1 or a.shape!=b.shape or a.shape!=conductance.shape or a.shape!=transfer.shape
            or (len(a) and (a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu'
                or np.any((a<0)|(b<0)|(a>=len(pressure))|(b>=len(pressure))|(a==b))))
            or not np.all(np.isfinite(conductance)&(conductance>0.))
            or not np.all(np.isfinite(transfer))):
        raise ValueError('Invalid sealed pressure edges in the shared-interface checkpoint')
    for key in ('transported_water_by_pressure_node_kg','reacted_water_by_pressure_node_kg'):
        water = np.asarray(topology[key])
        if water.shape!=pressure.shape or not np.all(np.isfinite(water)&(water>0.)):
            raise ValueError('Pressure-node solvent ledger disagrees with its pressure graph')
    np.testing.assert_allclose(np.sum(topology['reacted_water_by_pressure_node_kg']),np.sum(solvent),
                               rtol=2e-13,atol=0.)


def apply_liquid(worker, bulk, volume, pressure, temperature):
    porosity = np.asarray(volume)/bulk
    if not np.all(np.isfinite(porosity)&(porosity>0.)&(porosity<=1.+1e-12)):
        raise ValueError('Closed liquid exceeds the native reactor support')
    worker.set_field('porosity',np.minimum(porosity,1.))
    worker.set_field('pressure',np.asarray(pressure)/ATM_PA)
    worker.set_field('temperature',np.full(len(bulk),temperature))


def verify_raw(worker, native, stock, solvent):
    meta = json.loads((native/'checkpoint.json').read_bytes())
    engine = worker.engine
    physical_stock,aqueous = _reactors(native/'engine.raw',meta,1./engine.scaling.factor,
        {ph:i for i,ph in enumerate(engine.phases) if np.any(engine.modes[:,i]=='equilibrium')},{},len(engine.phases))
    np.testing.assert_allclose(physical_stock+engine.inert,stock,rtol=2e-13,atol=1e-24)
    raw_water = aqueous[:,1]/engine.scaling.factor
    np.testing.assert_allclose(raw_water,solvent,rtol=2e-10,atol=1e-20)
    return dict(maximum_raw_stock_defect_mol=float(np.max(np.abs(physical_stock+engine.inert-stock))),
                maximum_raw_water_defect_kg=float(np.max(np.abs(raw_water-solvent))))


def freeze_next_trial(worker, chemistry, layout, concentration, stock, pressure, temperature, duration, workspace):
    """Compare finite chemistry using the checkpointed capacity as a fixed support."""
    _,_,bulk,_,_,limits = chemistry
    apply_liquid(worker,bulk,layout.volume_m3,pressure,temperature)
    limit = replace(limits,stock=stock[:,limits.phases])
    start = worker.engine.time
    result = worker.advance(concentration,layout.volume_m3,start+duration,duration,
                            workspace/'next.raw','targeted',limits=limit)
    return dict(concentration=result['c'],stock=result['stock_mol'],
                solvent=result['native_solution_scalars'][:,2]/worker.engine.scaling.factor)


def save(root, worker, chemistry, layout, mobile_parents, closed, stock, identity):
    """Commit matching native RAW, exact solvent, and ordered physical evidence."""
    config,initial_stock,bulk,initial_water,_,limits = chemistry
    if config['kinetics'] or config['gas_screen'] is not None:
        raise ValueError('Local shared-interface restart is configured for finite liquid equilibrium')
    n = layout.n_mobile
    volume = np.asarray(closed['new_volume_m3'])
    pressure = np.r_[closed['mobile_pressure_Pa'],closed['film_pressure_Pa']]
    components = np.asarray(closed['component_mol'])
    solvent = np.asarray(closed['solvent_kg'])
    concentration = components/(1000.*volume[:,None])
    np.testing.assert_array_equal(closed['film_ids'],layout.film_ids)
    if len(mobile_parents)!=n or stock.shape[0]!=len(volume) or not np.all(np.isfinite(stock)&(stock>=0.)):
        raise ValueError('Native mineral inventory or coarse parent IDs disagree with the shared layout')
    topology = {key:closed[key] for key in ('pressure_Pa','edges_from','edges_to','conductance_m3_s_Pa',
        'internal_water_transfer_kg','film_outward_kg','transported_water_by_pressure_node_kg',
        'reacted_water_by_pressure_node_kg')}
    verify_topology(topology,pressure[n:],solvent)
    temperature = identity['temperature_C']
    config_record = {key:str(value) if isinstance(value,Path) else value
                     for key,value in config.items() if key!='precipitate'}

    root = Path(root)
    with TemporaryDirectory(prefix='shared-native-',dir=root.parent) as folder:
        workspace = Path(folder)
        apply_liquid(worker,bulk,volume,pressure,temperature)
        precision = worker.bind(concentration,volume,workspace/'liquid.raw','targeted')
        np.testing.assert_allclose(precision[:,2]/worker.engine.scaling.factor,solvent,rtol=2e-10,atol=1e-20)
        native = workspace/'native'
        worker.checkpoint(native)
        checks = verify_raw(worker,native,stock,solvent)
        assembly = _npz(initial_stock=initial_stock,bulk_m3=bulk,initial_water_m3=initial_water,
                        permissions=config['precipitate'],capacity=limits.capacity,
                        phases=limits.phases,sites=limits.sites,molar_volume=limits.molar_volume)
        model = dict(identity,assembly_sha256=sha256(assembly).hexdigest(),database_sha256=worker.engine.database_sha256,
                     native_engine_sha256=worker.engine.engine_sha256,component_names=list(worker.engine.components),
                     phase_names=list(worker.engine.phases),mobile_cell_parents=list(map(int,mobile_parents)),
                     film_ids=layout.film_ids.tolist(),film_owners=layout.cells.tolist())
        rows = []
        for i in range(len(volume)):
            film = None if i<n else int(layout.film_ids[i-n])
            owner = i if film is None else int(layout.cells[i-n])
            wall = None if film is None else [float(layout.area_m2[i-n]),float(layout.exchange_m3_s[i-n])]
            rows.append(dict(cell=i,film_id=film,mobile_row=owner,wall=wall,volume_m3=float(volume[i]),
                pressure_Pa=float(pressure[i]),solvent_kg=float(solvent[i]),component_mol=components[i].tolist(),
                phase_stock_mol=stock[i].tolist()))
        artifacts = {'engine.raw':(native/'engine.raw').read_bytes(),'native.json':(native/'checkpoint.json').read_bytes(),
                     'assembly.npz':assembly,'precision.npz':_npz(values=precision)}
        record = RollingStore(root).commit(shape=(len(volume),1,1),clock_s=worker.engine.time,metadata=dict(
            schema=SCHEMA,model=model,assembly_config=config_record,topology=topology,checks=checks),
            cells=rows,artifacts=artifacts,block_cells=32)
        # Diagnostic continuation on the still-live engine. This state is not
        # written to the checkpoint chain.
        next_reaction = freeze_next_trial(worker,chemistry,replace(layout,volume_m3=volume),
            concentration,stock,pressure,temperature,identity['trial_duration_s'],workspace)
    return record,next_reaction


def read_and_continue(root, workspace):
    checkpoint,rejected = RollingStore(root).recover(verify=True)
    header = checkpoint.manifest['metadata']
    if rejected or header.get('schema')!=SCHEMA:
        raise ValueError('An intact shared-interface native checkpoint is required')
    model = header['model']
    assembly = checkpoint.read_artifact('assembly.npz')
    if sha256(assembly).hexdigest()!=model['assembly_sha256']:
        raise ValueError('Shared-interface initialization does not match its identity')
    rows = list(checkpoint.read_cells())
    mobile = model['mobile_cell_parents']
    films = model['film_ids']
    n = len(mobile)
    if ([row['film_id'] for row in rows]!=[None]*n+films
            or [row['mobile_row'] for row in rows]!=list(range(n))+model['film_owners']):
        raise ValueError('Native row order disagrees with shared-interface identities')
    values = lambda key:np.array([row[key] for row in rows],dtype=float)
    area,exchange = np.asarray([row['wall'] for row in rows[n:]]).T
    layout = SharedMobileLayout(np.asarray(model['film_owners']),area,values('volume_m3'),exchange,np.asarray(films))
    stock,solvent,pressure = (values(key) for key in ('phase_stock_mol','solvent_kg','pressure_Pa'))
    verify_topology(header['topology'],pressure[n:],solvent)
    concentration = values('component_mol')/(1000.*layout.volume_m3[:,None])

    with np.load(BytesIO(assembly),allow_pickle=False) as arrays:
        initial_stock,bulk,initial_water,permissions,capacity = (arrays[key] for key in
            ('initial_stock','bulk_m3','initial_water_m3','permissions','capacity'))
        phases,sites = (tuple(map(int,arrays[key])) for key in ('phases','sites'))
        limits = Limits(phases,sites,arrays['molar_volume'],capacity,stock[:,phases])
    with np.load(BytesIO(checkpoint.read_artifact('precision.npz')),allow_pickle=False) as archived:
        precision = archived['values']
    config = header['assembly_config'] | dict(precipitate=permissions)
    chemistry = (config,initial_stock,bulk,initial_water,pressure,limits)
    native = workspace/'restored'
    native.mkdir()
    (native/'engine.raw').write_bytes(checkpoint.read_artifact('engine.raw'))
    (native/'checkpoint.json').write_bytes(checkpoint.read_artifact('native.json'))
    worker = ReactionWorker(0,1)
    worker.initialize(*chemistry[:4])
    try:
        if (worker.engine.database_sha256!=model['database_sha256']
                or worker.engine.engine_sha256!=model['native_engine_sha256']):
            raise ValueError('Native engine or database identity differs from checkpoint')
        worker.charge_knobs('regular')
        temperature = model['temperature_C']
        apply_liquid(worker,bulk,layout.volume_m3,pressure,temperature)
        time = worker.restore(native,precision)
        if time!=checkpoint.manifest['clock_s']:
            raise ValueError('Native accepted clock differs from its physical checkpoint')
        reread = worker.concentration()
        np.testing.assert_allclose(reread,concentration,rtol=1e-11,atol=1e-12)
        redump = workspace/'redump'
        worker.checkpoint(redump)
        checks = verify_raw(worker,redump,stock,solvent)
        next_reaction = freeze_next_trial(worker,chemistry,layout,concentration,stock,pressure,temperature,
                                          model['trial_duration_s'],workspace)
    finally:
        worker.close()
    return dict(checkpoint=checkpoint.manifest['id'],clock_s=time,mobile_domains=n,film_domains=len(films),
                maximum_native_concentration_defect_mol_L=float(np.max(np.abs(reread-concentration))),**checks),next_reaction


if __name__=='__main__':
    import argparse
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint_directory',type=Path)
    parser.add_argument('readback_directory',type=Path)
    args = parser.parse_args()
    args.readback_directory.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix='native-reopen-',dir=args.readback_directory) as folder:
        checks,next_reaction = read_and_continue(args.checkpoint_directory,Path(folder))
    np.savez_compressed(args.readback_directory/'continued.npz',**next_reaction)
    _write_json(args.readback_directory/'verification.json',dict(checks,pid=os.getpid()))
