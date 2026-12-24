"""Two-generation, engine-bound restart for CT verification intervals.

The physical clock stops after storage. The transport candidate is separately
labelled and must never be counted as an accepted chemical interval.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np

from .gem_system import GEMS,require,fingerprint
from .runtime_checkpoint import RollingStore


def hashfile(path):
    with path.open('rb') as src:
        h=sha256()
        for data in iter(lambda:src.read(1<<20),b''):
            h.update(data)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def files():
    state=('trial.npz','feedback.json','transport.json')
    native=['parent.json','chemical.json','restore.json','solve.json']
    for group in ('rock','inert','film'):
        native.append(group+'.jsonl.gz')
        native.extend(group+'/salts'+ext for ext in ('.lst','-dbr.json','-dch.json','-ipm.json'))
    for sub,items in (('parent',state),('native',native),('current',(*state,'linear.json','transfer.json'))):
        for item in items:
            yield sub+'-'+item.replace('/','-'),sub,item


def physical_rows(data, start=0, stop=None):
    films={int(i):j for j,i in enumerate(data['film_cells'])}
    reaction=({int(i):j for j,i in enumerate(data['reaction_film_cells'])}
              if 'reaction_film_cells' in data else films)
    n=len(data['pressure_Pa'])
    for i in range(start,n if stop is None else stop):
        row=dict(cell=i,pressure_Pa=float(data['pressure_Pa'][i]),
                 throat_mol=data['throat_mol'][i].tolist(),
                 solid_mol=data['solid_mol'][i].tolist(),pore_m3=data['pore_m3'][i].tolist())
        if 'throat_phases' in data:
            row['throat_phases']=data['throat_phases'].tolist()
        for domain in ('mobile','film'):
            values={}
            for name in ('aqueous_mol','volume_m3','solution_m3','storage_mol','trial_mol'):
                owners=films if name in ('volume_m3','storage_mol') else reaction
                if domain=='mobile' or i in owners:
                    j=i if domain=='mobile' else n+owners[i]
                    values[name]=data[name][j].tolist()
            if values:
                row[domain]=values
        if i in films:
            row['exchange_m3_s']=float(data['exchange_m3_s'][films[i]])
        yield row


class VerificationStore:
    """GEMS3K-only diagnostic histories, separate from formal scheduler clocks."""
    def __init__(self,root,model):
        require(model['chemistry_engine']==GEMS and model['transport_backend']=='PETSc' and
                model['scope']=='CT_DIAGNOSTIC' and model['interval_s']>=86400 and
                len(model['shape_zyx'])==3,'Wrong CT history binding')
        self.model=json.loads(json.dumps(model,allow_nan=False))
        self.store=RollingStore(root)

    def checked(self,dirs):
        old,native,new=(dirs[k] for k in ('parent','native','current'))
        m=self.model
        parent=load(native/'parent.json')
        flow=load(new/'feedback.json')
        meta=load(new/'transport.json')
        previous=load(old/'feedback.json')
        t=flow['chemical_time_s']
        dt=m['interval_s']
        require(parent['accepted_s']==meta['accepted_s']==0 and parent['state']=='TRIAL_ONLY'
                and flow['state']=='DIAGNOSTIC_ONLY' and t==parent['trial_s']==previous['chemical_time_s']+dt
                and t==load(old/'transport.json')['trial_s'] and t+dt==meta['trial_s']
                and parent['transport_sha256']==hashfile(old/'trial.npz')
                and parent['flow_sha256']==hashfile(old/'feedback.json')
                and flow['chemical']==hashfile(native/'chemical.json'),'Clock or physical parent changed')
        require(flow['grid']==previous['grid']==m['grid'] and flow['bath']==m['boundary']
                and meta['steps']==m['substeps'] and meta['names']==flow['components']==m['components']
                and flow['solid_phases']==m['phases'],'Boundary, grid or axes changed')
        chem=load(native/'chemical.json')
        returned=load(new/'transfer.json')
        require(set(chem)==set(returned)=={'rock','inert','film'} and all(
            not chem[k]['failed'] and chem[k]['count']==returned[k]['count']
            and chem[k]['system']==returned[k]['system'] for k in chem),'Unverified native archive')
        operators=load(new/'linear.json')['operators']
        require(operators and all(a['effective_backend']=='PETSc' and a['ranks']==m['ranks']
                and a['binary_sha256']==m['residual'] and all(int(k)>0 for k in a['convergence_reasons'])
                for a in operators) and operators[-1]['equation']=='mobile_interface_transport'
                and len(operators[-1]['passes'])==m['substeps']
                and meta['diagnostics']['maximum_conservation_shift_mol_L']==0
                and meta['diagnostics']['maximum_local_scaled_defect']<=1.e-9,'Invalid PETSc receipt')
        with np.load(new/'trial.npz',allow_pickle=False) as archive:
            data=dict(archive)
        n=int(np.prod(m['shape_zyx']))
        count=n+len(data['film_cells'])
        require(data['components'].tolist()==m['components'] and data['phase'].tolist()==m['phases']
                and fingerprint(data['film_cells'].tolist())==m['film_sha256']
                and data['pressure_Pa'].shape==(n,) and data['solid_mol'].shape[0]==n
                and data['trial_mol'].shape==data['storage_mol'].shape==(count,len(m['components']))
                and count==sum(r['count'] for r in chem.values())
                and all(np.isfinite(a).all() and (a>=0).all() for k,a in data.items()
                        if k not in ('components','phase')),'Physical state incomplete')
        return t,data

    def commit(self,previous,native,current,*,parent,validate):
        dirs=dict(parent=Path(previous),native=Path(native),current=Path(current))
        sources={key:(dirs[sub]/name,hashfile(dirs[sub]/name)) for key,sub,name in files()}
        clock,data=self.checked(dirs)
        m=self.model
        if parent is None:
            require(sources['parent-trial.npz'][1]==m['anchor_sha256'],'Unregistered CT start state')
        else:
            prior,failures=self.store.recover()
            require(prior.manifest['id']==parent and prior.manifest['metadata']['model']==m and
                    all(sources['parent-'+name][1]==prior.manifest['artifacts']['current-'+name]
                        for name in ('trial.npz','feedback.json','transport.json')),'Wrong CT generation')
        require(validate(dirs,data) is True,'Independent physical checks required')
        metadata=dict(model=m,controller=dict(physical_s=clock,
                      pending_transport_s=clock+m['interval_s'],formal_s=0),
                      chemistry=load(dirs['native']/'chemical.json'),
                      physical_recovery=load(dirs['current']/'transfer.json'))
        return self.store.commit(shape=m['shape_zyx'],clock_s=clock,metadata=metadata,
                                 cells=physical_rows(data),artifacts=sources,parent=parent)

    @contextmanager
    def restore(self):
        """Materialize only the allow-listed files, validate rows and yield private paths."""
        cp,failures=self.store.recover()
        state=cp.manifest
        require(state['metadata']['model']==self.model and state['shape_zyx']==self.model['shape_zyx']
                and set(state['artifacts'])=={k for k,_,_ in files()},'Wrong checkpoint model or payload')
        with TemporaryDirectory(prefix='ct-restore-') as path:
            dirs={k:Path(path)/k for k in ('parent','native','current')}
            for key,sub,name in files():
                dest=dirs[sub]/name
                dest.parent.mkdir(exist_ok=True,parents=True)
                dest.write_bytes(cp.read_artifact(key))
            t,data=self.checked(dirs)
            require(state['clock_s']==t and state['metadata']['controller']==dict(physical_s=t,
                    pending_transport_s=t+self.model['interval_s'],formal_s=0)
                    and state['metadata']['chemistry']==load(dirs['native']/'chemical.json')
                    and state['metadata']['physical_recovery']==load(dirs['current']/'transfer.json')
                    and all(a==b for a,b in zip(cp.read_cells(),physical_rows(data),strict=True)),
                    'CT generation does not reproduce the physical domains')
            yield cp,failures,dirs
