"""Verified inlet switch from the last stored physical CT state.

The prior transport proposal is an audit reference, never the initial liquid.
Restrict this adapter to the tested 25^3 single-temperature diagnostic model.
"""
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np

from . import class_hydraulics
from .ct_throats import LOCAL_COMPONENT_POLICY
from .ct_verification_store import VerificationStore,hashfile,load
from .gem_ct_feedback import material_from_projection
from .gem_system import fingerprint, require, verified, check_tp
from .interface_domains import Layout


def put(path, data):
    with path.open('x') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        f.write('\n')


def configuration(path):
    record=load(path)
    p=record['payload']
    m=p['model']
    require(record['sha256']==fingerprint(p) and p['schema']=='frreact.ct-interval/1'
            and m['scope']==p['scope']=='CT_DIAGNOSTIC' and p['sample']==m['sample']
            and p['chemistry_engine']==m['chemistry_engine']=='GEMS3K'
            and p['transport_backend']==m['transport_backend']=='PETSc'
            and p['steps']==m['substeps']==16 and p['interval_s']==m['interval_s']==86400
            and p['old_bath']==m['boundary']=='G' and p['new_bath']=='W'
            and m['shape_zyx']==[25]*3 and m['ranks']==30,'Invalid diagnostic CT specification')
    for key,item in p['inputs'].items():
        require(hashfile(Path(item['path']))==item['sha256'],'Changed input '+key)
    require(m['boundary_sha256']==p['inputs']['G']['sha256'] and
            p['inputs']['initial']['sha256']==m['geometry'] and
            fingerprint(p['table'])==m['table'] and
            hashfile(Path(os.environ['FRREACT_RESIDUAL']))==m['residual'],'Wrong model')
    for key in ('rock','inert','film'):
        system=p['systems'][key]
        b=system['binding']
        s,_=verified(b)
        check_tp(s,p['table']['T_K']-273.15,p['table']['P_Pa'])
        require(system['identity']['system_sha256']==b['sha256'] and
                system['identity']['engine_sha256']==m['gems'] and
                system['identity']['bridge_sha256']==m['bridge'] and
                b['mode']==m['package_controls']['mode']=='SIA' and
                s['DK']==m['package_controls']['DK'] and s['DHB']==m['package_controls']['DHB'],
                'Unbound engine, system or controls')
    return p


def feed_vector(bath,keys,temperature_C):
    require(keys[0]=='water_tracer' and len(set(keys))==len(keys)
            and set(bath['inventory'])<=set(keys[1:]),'Boundary axis mismatch')
    data=bath['thermal'][str(temperature_C)]
    require(data['solution_m3']>0 and data['free_water_mol']>0 and
            abs(data['charge_mol_eq'])<1.e-12,'Invalid feed')
    x=np.array([data['free_water_mol']]+[bath['inventory'].get(k,0.) for k in keys[1:]])
    require(np.isfinite(x).all() and (x>=0).all(),'Invalid dissolved input')
    return x/(1000.*data['solution_m3'])


class CTParent:
    def __init__(self,p):
        self.p=p
        self.model=m=p['model']
        self.table=doc=p['table']
        from .gem_design import require_ct_permissions
        self.permissions_by_phase=require_ct_permissions(m)
        paths={k:Path(item['path']) for k,item in p['inputs'].items()}
        a=self.initial=load(paths['initial'])
        require(a['sample']==p['sample'] and p['inputs']['grid']['sha256']==m['grid']==a['grid_sha256']
                and a['ct_array_sha256']==p['inputs']['labels']['sha256']
                and a['source_template_sha256']==p['inputs']['template']['sha256'],'Changed CT')
        with np.load(paths['grid'],allow_pickle=False) as archive:
            self.g=g=dict(archive)
        self.inp=load(paths['template'])['parameters']
        self.flow=load(paths['flow'])
        self.labels=np.fromfile(paths['labels'],dtype=np.uint8).reshape((300,)*3)
        self.reference=material_from_projection(g,doc,self.inp['config'],aliases=p['aliases'],
                                               dissolution_only=m['dissolution_only'],
                                               permissions=self.permissions_by_phase)
        self.target=int(g['film_label'])
        self.mass=next(r['mass_kg_mol'] for r in doc['species'] if r['key']=='H2O(aq)')
        self.keys=m['components']
        require(doc['T_K']==573.15 and doc['P_Pa']==2.e7,'Boundary requires fixed 300 C and 20 MPa')
        self.vectors={k:feed_vector(load(paths[k]),self.keys,300) for k in ('W','G')}
        require(not np.array_equal(self.vectors['W'],self.vectors['G']),'Identical inlet vectors')
        self.store=VerificationStore(p['parent']['path'],m)
        self.check_head()
        with self.store.restore() as (cp,failures,dirs):
            current=dirs['current']
            self.parent=cp.manifest['id']
            require(not failures and self.parent==p['parent']['generation']['id'],'Recovered another generation')
            self.start=cp.manifest['clock_s']
            self.end=self.start+p['interval_s']
            self.feedback=load(current/'feedback.json')
            self.proposal=load(current/'transport.json')
            with np.load(current/'trial.npz',allow_pickle=False) as archive:
                self.old=old=dict(archive)
        self.material=replace(self.reference,stock=old['solid_mol'])
        self.layout=layout=self.split(self.material)
        require(self.feedback['bath']==p['old_bath'] and self.feedback['chemical_time_s']==self.start
                and self.proposal['trial_s']==self.end and list(self.material.phases)==m['phases']
                and np.array_equal(layout.volume_m3,old['volume_m3'])
                and np.array_equal(layout.cells,old['film_cells'])
                and np.array_equal(self.material.pore(),old['pore_m3'])
                and np.array_equal(layout.exchange_m3_s,old['exchange_m3_s']),'Physical parent changed')
        for value in old.values():
            value.flags.writeable=False

    def check_head(self):
        require(load(self.store.store.head)[0]==self.p['parent']['generation'],'Stale parent')

    def split(self,material):
        pore=material.pore()
        return Layout.create(pore.sum(axis=1),pore[:,self.inp['target']],self.g['wall_area_m2'],
                             **self.initial['film_settings'])

    def prepare(self,world):
        require(world.size==self.model['ranks'],'Wrong CT communicator')
        world.transport_method=self.flow['transport']
        world.mobile_rows=self.layout.n_mobile
        world.component_groups=self.flow['resources']['component_groups']
        self.prepare_hydraulics()

    def prepare_hydraulics(self):
        """Bind the same CT ports for production and saved-state pressure analysis."""
        from transport_runtime.initial_state import reference_field
        from transport_runtime.advance import throat_placement
        shape=tuple(self.g['shape_zyx'])
        grid_spec=self.inp.get('grid') or {}
        factor=grid_spec.get('factor')
        if factor is None:
            ratios={n//c if c and n%c==0 else -1 for n,c in zip(self.labels.shape,shape)}
            require(len(ratios)==1 and next(iter(ratios))>=1,'Invalid nested CT grid factor')
            factor=next(iter(ratios))
        require(type(factor) is int and factor>=1
                and all(n==c*factor for n,c in zip(self.labels.shape,shape)),
                'Invalid nested CT grid factor')
        axis=((grid_spec.get('hydraulic') or {}).get('axis')
              or ((self.inp.get('config') or {}).get('hydraulics') or {}).get('axis'))
        if axis is None:
            boundary=(self.initial or {}).get('boundary') or {}
            inlet=boundary.get('inlet')
            axis=inlet[0] if isinstance(inlet,str) and len(inlet)==2 else None
        require(axis in ('x','y','z'),'Invalid CT hydraulic axis')
        raw=class_hydraulics.build_grid(self.labels,self.g['class_ids'].tolist(),factor,axis)
        raw.update(water_m3=self.reference.pore().sum(axis=1).reshape(shape),
                   bulk_m3=self.reference.volume.sum(axis=1).reshape(shape))
        data=self.data=dict(config=self.inp['config'],grid=self.inp['grid'],target=self.inp['target'],
                            materials=self.reference,target_inlet_m3_s=self.initial['boundary']['inlet_flow_m3_s'])
        self.placement=pl=throat_placement(data,self.labels,LOCAL_COMPONENT_POLICY)
        aperture=pl.aperture
        mapping=self.initial.get('label_to_slot')
        if mapping and any(k!=v for k,v in mapping.items()):
            # A reserved empty slot changes column indices, never native voxels.
            # Compare both half-face material axes in the original CT ordering.
            index=np.full(len(self.reference.ids),-1,dtype=int)
            for j,label in enumerate(sorted(mapping,key=int)):
                index[self.reference.ids.index(mapping[label])]=j
            ports=[]
            for face,a,b,g,h,wa,wb in aperture.ports:
                require((index[g]>=0).all() and (index[h]>=0).all(),'Unmapped CT port')
                ports.append((face,a,b,index[g],index[h],wa,wb))
            aperture=replace(aperture,ports=tuple(ports))
        require(aperture.port_sha256()==self.initial['ports_sha256'] and
                np.allclose(pl.capacity_m3,self.g['throat_m3'],rtol=1.e-14,atol=0.),'Changed ports')
        data['source'],_=reference_field(raw,data['grid'],self.reference,data['config'],raw['water_m3'])

    def hydraulics(self,material,layout,occupied):
        from transport_runtime.advance import flow_at,transport_field
        flow,cnd=flow_at(self.data,material,self.placement,occupied)
        graph,_,_,report,faces=transport_field(self.data,flow,layout.aggregate(layout.volume_m3),cnd)
        if getattr(self,'retain_faces',False):
            self.endpoint_faces=faces
        return graph,report,flow,cnd

    def move(self,graph,layout,liquid,bath,*,substeps=None):
        from transport_runtime.reaction import transport
        if substeps is None:
            substeps=self.p['steps']
        liters=1000.*layout.volume_m3[:,None]
        c,into,out,diag=transport(dict(graph=graph,feed=bath,vectors={bath:self.vectors[bath]},
                  physical=dict(start_s=0.,end_s=self.p['interval_s'])),layout,substeps,
                  concentration=liquid/liters)
        trial=c*liters
        residual=trial.sum(axis=0)-liquid.sum(axis=0)-into+out
        require(np.isfinite(trial).all() and (trial>=0).all()
                and diag['maximum_conservation_shift_mol_L']==0
                and diag['maximum_local_scaled_defect']<=1.e-9
                and (abs(residual)<=2.e-10*(liquid.sum(axis=0)+abs(into)+1.e-20)).all(),
                'Invalid transport result')
        return trial,dict(diagnostics=diag,steps=substeps,names=self.keys,bath=bath,
                          inlet_mol=into.tolist(),outlet_mol=out.tolist(),residual_mol=residual.tolist(),
                          min_inventory=trial.min(axis=0).tolist(),accepted_s=0)

    def prepare_inlet(self,world,dest,*,control):
        self.prepare(world)
        from transport_runtime.advance import archived_hydraulics
        graph,flow,_,_=archived_hydraulics(self,self.material,self.layout,self.old['throat_mol'],self.feedback['after'])
        for k in ('face_array_sha256','required_pressure_drop_Pa','effective_K_m2'):
            require(flow[k]==self.feedback['after'][k],'Changed parent hydraulics '+k)
        if control:
            fresh,audit=self.move(graph,self.layout,self.old['storage_mol'],self.p['old_bath'])
            require(np.array_equal(fresh,self.old['trial_mol']) and all(audit[k]==self.proposal[k]
                    for k in ('inlet_mol','outlet_mol','residual_mol')),'Unchanged inlet failed replay')
            put(dest/'control.json',audit)
        feed=self.p['new_bath']
        trial,receipt=self.move(graph,self.layout,self.old['storage_mol'],feed)
        require(not np.array_equal(trial,self.old['trial_mol']),'Stale transport proposal')
        with (dest/'transport.npy').open('xb') as f:
            np.save(f,trial,allow_pickle=False)
        receipt.update(parent=self.parent,input=fingerprint(self.p),start_s=self.start,trial_s=self.end,
                       prior_bath=self.p['old_bath'],inlet_sha256=self.p['inputs'][feed]['sha256'],
                       trial_sha256=hashfile(dest/'transport.npy'),hydraulic=flow)
        self.check_head()
        put(dest/'transport.json',receipt)
        return trial
