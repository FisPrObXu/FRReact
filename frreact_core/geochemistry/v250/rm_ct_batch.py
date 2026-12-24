"""Collective diagnostic CT reaction with independent native RAW checkpoints."""
from pathlib import Path
from time import perf_counter
import numpy as np
from .ct_inlet import put,load,hashfile
from .gem_system import require,fingerprint
from .rm_point import compile_point
from .rm_point_batch import PointBatch
from .refined_transport import ConservativeWorld
from geochemistry.rc3.runtime import engine_sha256


class CommonWorld(ConservativeWorld):
    def _local(self,command,option,part):
        if command!='point':
            return super()._local(command,option,part)
        start = perf_counter()
        try:
            return shard(option,*part)
        finally:
            self.chemistry_s += perf_counter()-start


def shard(opts,index,ids,jobs,receipt):
    table,spec,db,controls,group,folder,identity = opts
    require(hashfile(db)==identity['database'] and engine_sha256()==identity['engine'],
            'RM library or table mismatch')
    batch = PointBatch(table,spec,controls['permissions'][group],controls['dissolve'])
    path = folder/f'{group}-{index:02d}.npz'
    key = fingerprint([controls,identity,group,index,ids.tolist(),jobs])
    restart = None
    if receipt is not None:
        require(receipt['identity']==key and hashfile(path)==receipt['sha256'],'Shard changed')
        with np.load(path,allow_pickle=False) as data:
            require(np.array_equal(ids,data['ids']) and data['key'].item()==key,'Wrong cold cells')
            restart = data['raw'].tobytes().decode(),data['values']
    before = perf_counter()
    if restart is None:
        raw,values,rows,bad = batch.solve(db,jobs)
        if bad:
            for r in bad:
                r['row'] = int(ids[r['index']])
            put(path.with_suffix('.json'),bad)
    else:
        raw,values = batch.run(db,jobs,restart=restart)
        require(raw==restart[0],'RM RAW changed after native reload')
        rows = batch.audit(jobs,raw,values)
    seconds = perf_counter()-before
    if restart is None:
        with path.open('xb') as stream:
            np.savez_compressed(stream,ids=ids,key=key,raw=np.frombuffer(raw.encode(),dtype='u1'),values=values)
    trace = path.with_suffix('.json')
    record = dict(identity=key,sha256=hashfile(path),count=len(ids),
                  rejection=hashfile(trace) if trace.exists() else None)
    return record,seconds,tuple(np.asarray(x) for x in zip(*rows,strict=True))


def run_grid(world,p,folder,solvent,*,cold):
    start = perf_counter()
    database,spec = compile_point(p.table,p.keys[1:],p.phases,solvent)
    db = folder/'point.dat'
    if not cold:
        folder.mkdir()
        with db.open('x') as stream:
            stream.write(database)
        put(folder/'spec.json',spec)
    require(db.read_text()==database and load(folder/'spec.json')==spec,'Wrong point database')
    controls = dict(permissions=p.permissions,dissolve=p.dissolve,parent=p.parent,
                    scope='CT_DIAGNOSTIC',engine='PhreeqcRM',chemical_s=p.end,accepted_s=0,
                    input=fingerprint(p.p['inputs']),components=p.keys)
    identity = dict(engine=engine_sha256(),database=hashfile(db),source=fingerprint(spec),
                    modules={k:hashfile(Path(__file__).with_name(k+'.py')) for k in
                    ('rm_ct_batch','rm_point','rm_point_batch','ct_common')})
    previous = load(folder/'chemical.json') if cold else None
    if cold:
        require(previous['identity']==identity and previous['controls']==controls,'Incompatible RM restart')
    n = len(p.aq)
    stock = np.zeros_like(p.shared.stock)
    liquid = np.full_like(p.aq,np.nan)
    vs = np.full(n,np.nan)
    ph = np.full(n,np.nan)
    metrics = np.full((n,8),np.nan)
    receipts = {}
    costs = {}
    for group,indices in p.groups.items():
        parts = []
        for j in range(world.size):
            ids = indices[j::world.size]
            saved = previous['shards'][group][j] if cold else None
            parts.append((j,ids,list(p.jobs(group,ids)),saved))
        opts = p.table,spec,db,controls,group,folder,identity
        results = world.dispatch('point',opts,parts[::-1] if cold else parts)
        records,costs[group] = [],[]
        for (_,ids,_,saved),(record,seconds,arrays) in zip(parts,results[::-1] if cold else results,strict=True):
            require(not cold or record==saved,'Cold receipt changed')
            records.append(record)
            costs[group].append(seconds)
            x,aq,vol,h,checks = arrays
            cols = [p.phases.index(k) for k in p.permissions[group]]
            stock[np.ix_(ids,cols)] = x*p.dose[ids,None]
            axes = ['water_tracer','H']+spec['axes'][2:]
            liquid[ids] = aq[:,[axes.index(k) for k in p.keys]]*p.dose[ids,None]
            vs[ids] = vol*p.dose[ids]
            ph[ids] = h
            metrics[ids] = checks
        receipts[group] = records
        print('GROUP',group,len(indices),metrics[indices].max(0).tolist(),flush=True)
    require(np.isfinite(metrics).all() and np.isfinite(ph).all() and np.isfinite(liquid).all()
            and (liquid>=0).all() and (vs>0).all(),'Incomplete or invalid return')
    p.check_head()
    data = dict(controls=controls,identity=identity,shards=receipts,
                metric_names=['element','charge','O_projection','aqueous','solid','H2','O2','water_logK_shift'],
                maxima=metrics.max(0).tolist(),minima=metrics.min(0).tolist(),pH=[ph.min(),ph.max()])
    if cold:
        require(data==previous,'Different cold readback')
    else:
        put(folder/'chemical.json',data)
    timing = dict(seconds=perf_counter()-start,native_s=costs,ranks=world.dispatch('resources'))
    if not cold:
        put(folder/'solve.json',timing)
    return stock,liquid,vs,ph,metrics,timing
