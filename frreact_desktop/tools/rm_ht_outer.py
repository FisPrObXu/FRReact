"""Opt-in HT time-step comparison. Runs only on a copy below frreact_core/.tmp.

No scheduler, production ledger, or production checkpoint writer is used.
The isolated MPI driver replaces only the parcel-count driver. Transport,
chemistry, closure, Darcy feedback and native checkpoint recovery are shared.
"""
from contextlib import chdir,contextmanager
from dataclasses import asdict
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from geochemistry.v250 import gem_conditions, gem_faces, gem_production as gp, gem_coupling_clock
from geochemistry.v250.rm_cycle import passage_time
from transport_runtime.contract import LIMITS
from geochemistry.v250 import rm_cycle_contact as cycle, rm_ht_plan, rm_throughflow, step_clock
from geochemistry.v250.gem_system import require, fingerprint
from geochemistry.v250.runtime_checkpoint import RollingStore
from frreact_desktop.core.geo_request import store,encode
from frreact_desktop.core import rm_outer_control as control

SCRATCH=Path(__file__).resolve().parents[2]/'frreact_core'/'.tmp'
DAY=86400.
VERSION='rm-outer-trial/2'
RULES=control.RULES


class Rejected(RuntimeError):
    """A numerical failure can only retry from the unchanged parent."""


def observation(cp, shape, names, elements):
    d=cp.directory
    r=gp.load(d/'feedback.json')
    it=gp.load(d/'interval.json')
    transport=it['transport']
    renewal=r.get('renewal',{})
    with np.load(d/'trial.npz') as z:
        stock,pore=z['solid_mol'].sum(1),z['pore_m3'].sum(1)
        checks=z['native_residuals'].max(0)
        require(list(z['phase'])==names and list(z['components'])==elements==transport['names']
                and np.isfinite(checks).all() and checks[1]<1.e-12 and max(checks[2:])<.01
                and np.isfinite(pore).all() and min(pore)>=0 and
                math.isclose(pore.sum(),r['pore_after_m3'],rel_tol=1.e-10),
                'Inconsistent chemistry or pore volume')
        aqueous=z['storage_mol'].sum(0)
        transfer=z['reaction_delta_mol']
        gross=np.array([np.maximum(transfer,0).sum(0),np.maximum(-transfer,0).sum(0)])
    if renewal:
        gross=np.array([[n['precipitated_mol'],n['dissolved_mol']] for n in renewal['nodes']]).sum(0)
    with np.load(d/'darcy.npz') as z:
        faces=gem_faces.internal(z,shape,r['after'],exact=True)
    budget=renewal.get('budget',{}).get('max_budget_fraction')
    error=renewal.get('transport_error')
    k=r['after']['effective_K_m2']
    require(k>0 and math.isfinite(k) and r['peak_local_fraction']<=1
            and (not renewal or (budget<=1 and error<=1.e-9)), 'Failed native closure')
    audit=dict(peak_local_fraction=r['peak_local_fraction'],budget_fraction=budget,
               transport_error=error,checks=checks.tolist(),feed_m3=r['throughflow']['net_volume_m3'],
               storage_residual_mol=max(map(abs,r['storage_residual_mol'])))
    amounts=np.array([transport['inlet_mol'],transport['outlet_mol'],
                      r['bath_in_mol'],r['bath_out_mol'],aqueous])
    require(it['parent']==cp.manifest['parent'] and it['end_s']==cp.manifest['clock_s']
            and it['duration_s']==it['end_s']-it['start_s']>0, 'Changed checkpoint clock')
    return dict(stock=stock,pore=pore,gross=gross,amounts=amounts,K=k,faces=faces,audit=audit,
                interval=it,receipt=gp.load(d.parent.parent/'receipt.json'))


def section(path, shape, names, elements):
    """Join equal substeps without summing endpoint stocks or face rates."""
    if not isinstance(path,tuple):
        return observation(path,shape,names,elements)
    first,_=path
    a,b=[observation(cp,shape,names,elements) for cp in path]
    u,v=a['interval'],b['interval']
    require(u['end_s']==v['start_s'] and first.manifest['id']==v['parent']
            and u['end_s']==step_clock.partition(u['start_s'],v['end_s'],2)[1] and
            all(u[k]==v[k] for k in ('point','bath','solution'))
            and a['receipt']['nodes']==b['receipt']['nodes'],'Invalid substep history')
    b['interval']=dict(v,start_s=u['start_s'],parent=u['parent'],duration_s=v['end_s']-u['start_s'])
    b['amounts'][:4]+=a['amounts'][:4]
    b['gross']+=a['gross']
    b['audit']=dict(feed_m3=a['audit']['feed_m3']+b['audit']['feed_m3'],
                    substeps=[a['audit'],b['audit']])
    b['receipt']=dict(nodes=b['receipt']['nodes'],substeps=[a['receipt'],b['receipt']])
    return b


def compare(parent, full, mid, fine, geometry, material):
    shape=tuple(map(int,geometry['shape_zyx']))
    vm=material.vm
    voxel=float(geometry['voxel_m3'])
    bulk=voxel*int(geometry['count'].sum())
    names=list(material.phases)
    with np.load(parent.directory/'trial.npz') as z:
        elements=z['components'].tolist()
        require(z['phase'].tolist()==names,'Changed mineral basis')
        initial=z['solid_mol'].sum(1)
    a,m,b=rows=[section(cp,shape,names,elements) for cp in (full,mid,fine)]
    middle=mid[-1] if isinstance(mid,tuple) else mid
    u,v,w=[x['interval'] for x in rows]
    require(u['start_s']==v['start_s']==parent.manifest['clock_s'] and
            u['parent']==v['parent']==parent.manifest['id'] and w['parent']==middle.manifest['id']
            and v['end_s']==w['start_s']==step_clock.partition(u['start_s'],u['end_s'],2)[1]
            and u['end_s']==w['end_s']
            and all(u[k]==v[k]==w[k] for k in ('point','bath','solution'))
            and len({r['receipt']['nodes'] for r in rows})==1
            and math.isclose(a['audit']['feed_m3'],m['audit']['feed_m3']+b['audit']['feed_m3'],
                             rel_tol=1.e-9),'Step branches have different boundary histories')
    result,issues=control.mineral_error(names,vm,voxel,shape,initial,a['stock'],m['stock'],b['stock'])
    for r,previous in zip(rows,[initial,initial,m['stock']],strict=True):
        deposit,loss=r['gross']
        require(np.allclose((r['stock']-previous).sum(0),deposit-loss,
                            atol=1.e-18,rtol=1.e-8),'Mineral change does not match native extents')
    for j,name in enumerate(names):
        result['phases'][name].update(precipitated_mol=[a['gross'][0,j],m['gross'][0,j]+b['gross'][0,j]],
                                     dissolved_mol=[a['gross'][1,j],m['gross'][1,j]+b['gross'][1,j]])
    # One native CT voxel of the host phase, with P and F tied to Ca5(PO4)3F.
    floors=np.full(len(elements),voxel/np.median(vm))
    for name,mult in [('P',3),('F',1)]:
        if name in elements and 'Fluorapatite' in names:
            floors[elements.index(name)]=mult*voxel/vm[names.index('Fluorapatite')]
    fine_amounts=b['amounts'].copy()
    fine_amounts[:4]+=m['amounts'][:4]
    result['elements'],flux_issues=control.element_error(elements,floors,a['amounts'],fine_amounts)
    issues.extend(flux_issues)
    flow=control.flow_error(a['faces'],b['faces'])
    porosity=[r['pore'].sum()/bulk for r in (a,b)]
    pore_l1=abs(a['pore']-b['pore']).sum()/b['pore'].sum()
    k_error=abs(a['K']/b['K']-1)
    for key,err,limit in [('K',k_error,RULES.permeability),('porosity',pore_l1,RULES.porosity),
                          ('flow',max(flow['max_section_tv'],flow['signed_l1']),RULES.flow)]:
        if err>limit:
            issues.append(key)
    result.update(passed=not issues,issues=issues,flow=flow,porosity=porosity,pore_l1=pore_l1,
                  permeability_m2=[a['K'],b['K']],K_relative=k_error,voxel_m3=voxel,
                  audits=[r['audit'] for r in rows],receipts=[r['receipt'] for r in rows])
    return result


def isolated(path):
    p=Path(path).resolve()
    require(not SCRATCH.is_symlink() and p!=SCRATCH.resolve() and p.is_relative_to(SCRATCH.resolve()),
            'Outer trials require an isolated path under frreact_core/.tmp')
    return p


def aligned_pair(t,boundary,wanted,limits,*,retry_end=None):
    """Reserve space for two legal half steps on either side of an event."""
    minimum=2*limits['minimum_s']
    if boundary-t<minimum or wanted<minimum:
        return None
    if retry_end is None:
        end=rm_throughflow.aligned_end(t,boundary,wanted,dict(limits,minimum_s=minimum))
    else:
        # The previous midpoint is already an absolute checkpoint clock.
        require(retry_end-t==wanted and retry_end<boundary,'Changed trial retry interval')
        if boundary-retry_end<minimum:
            return None
        end=retry_end
    parts=step_clock.partition(t,end,2)
    return end if all(b-a>=limits['minimum_s'] for a,b in zip(parts,parts[1:])) else None


def capture(source,destination):
    """Copy one already-balanced generation. Never obtain a production write lock."""
    from frreact_desktop.core.ct_snapshots import FILE,read_times
    source=Path(source).resolve(strict=True)
    request=source/(source.name+'.json')
    req=gp.load(request)
    require(fingerprint(req)==source.name and rm_ht_plan.production_policy(req)
            ==rm_throughflow.VERSION,'Invalid signed HT residence request')
    rm_ht_plan.verify(req)
    destination=isolated(destination)
    require(not destination.is_relative_to(source) and not destination.exists(),
            'Choose a new, separate seed directory')
    cp,failed=RollingStore(source/'checkpoints').recover()
    require(cp and not failed,'No intact primary generation available')
    digest=gp.hashfile(cp.directory/'manifest.json')
    receipt=source/'balances'/(cp.directory.name+'.json')
    proof=gp.load(receipt)
    require(proof['manifest_sha256']==digest and proof['checkpoint']==cp.directory.name
            and proof['clock_s']==cp.manifest['clock_s'],'Incomplete balance receipt')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root=Path(tmp)/source.name
        (root/'balances').mkdir(parents=True)
        store(root/request.name,encode(req))
        store(root/'balances'/receipt.name,encode(proof))
        if (source/FILE).exists():
            shutil.copyfile(source/FILE,root/FILE)
            read_times(root)
        reader=RollingStore(root/'checkpoints')
        shutil.copytree(cp.directory,reader.root/cp.directory.name)
        store(reader.head,encode([dict(id=cp.directory.name,sha256=digest)]))
        copied,failed=reader.recover()
        require(not failed and copied.manifest==cp.manifest,'Invalid copy')
        destination.mkdir()
        root.rename(destination/root.name)
    return destination/source.name


class TrialGrid(gp.Grid):
    def hydraulics(self,*args,**kwargs):
        # Capture the actual signed faces from the final pressure solve. The
        # regular worker keeps these only at major stage boundaries.
        self.retain_faces=True
        return super().hydraulics(*args,**kwargs)


def _fixed_parcels(world,g,old,interval,folder,*,window=None,graph=None,layout=None):
    # The external comparator owns adaptation. Keep native balance checks
    # and make the independent trial policy visible in the interval hash.
    if window is None:
        return cycle._integrate(world,g,old,interval,folder)
    require(isinstance(window,rm_throughflow.Residence) and
            g.model['residence']==rm_throughflow.policy(),'Unexpected HT trial model')
    interval['outer_trial']=VERSION

    def evidence(delta,calls,turnover):
        return dict(sampling=VERSION,reason=None,extra_calls=0,duration_s=interval['duration_s'],
                    net_mol=delta.sum(0).tolist(),next_nodes=window.nodes,age=0,tested_s=0.,
                    attempts=[dict(nodes=window.nodes,calls=calls,comparison=None)])

    return cycle._integrate(world,g,old,interval,folder,window=window,graph=graph,
                            layout=layout,assess=evidence)


@contextmanager
def _trial_driver():
    # Grid.advance resolves this function locally. Limit the alternate policy
    # to this private, single-threaded MPI coordinator, never the worker service.
    original=cycle.integrate
    try:
        cycle.integrate=_fixed_parcels
        yield
    finally:
        cycle.integrate=original


def setup(world,p):
    c=gp.controls
    c.local_basis(p)
    world.trace_transport=c.trace_transport(p)
    world.darcy_gamg=c.darcy_controls(p)
    world.reference_gamg=c.reference_controls(p)
    world.static_bath_gamg=c.static_bath_controls(p)
    world.static_bath_fsum=c.static_bath_fsum(p)
    world.transient_storage_gamg=c.transient_storage_controls(p)
    bounded=c.bounded(p['model'])
    if bounded or getattr(world,'bounded_ct',False):
        require(world.dispatch('gem_ct_numerics',dict(numerics=p['model'].get('numerics','strict')))
                ==[bounded]*world.size,'CT numerical controls differ across ranks')


class Trial:
    def __init__(self,world,root,work):
        self.world=world
        self.root=isolated(root)
        self.work=isolated(work)
        require(isolated(self.root/'checkpoints')==self.root/'checkpoints',
                'Redirected seed checkpoints')
        require(not (self.work.is_relative_to(self.root) or self.root.is_relative_to(self.work)),
                'Trial output overlaps seed')
        self.req=gp.load(self.root/(self.root.name+'.json'))
        require(fingerprint(self.req)==self.root.name and rm_ht_plan.production_policy(self.req)
                ==rm_throughflow.VERSION,'Expected a signed HT residence request')
        self.plan=rm_ht_plan.verify(self.req)
        require(world.size==self.plan['model']['ranks'],'Use the registered MPI size')
        self.schedule=self.req['schedule']
        self.plan['model']['request']=self.root.name
        setup(world,self.plan)
        self.first,damaged=RollingStore(self.root/'checkpoints').recover()
        require(not damaged and self.first is not None,'Invalid trial seed')
        receipt=gp.load(self.root/'balances'/(self.first.manifest['id']+'.json'))
        require(receipt['manifest_sha256']==gp.hashfile(self.first.directory/'manifest.json')
                and receipt['checkpoint']==self.first.manifest['id']
                and receipt['clock_s']==self.first.manifest['clock_s'],
                'Checkpoint is not a verified acceptance')
        self.work.mkdir(parents=True,exist_ok=True)
        self.cold(self.first)
        self.steps={}
        self.rejections=[]
        self.costs=[]
        self.limits=gem_coupling_clock.limits(LIMITS)
        from frreact_desktop.core.ct_snapshots import read_times
        self.snapshots=read_times(self.root)

    def grid(self,point,reader):
        grid=TrialGrid(gem_conditions.at_point(deepcopy(self.plan),point),point)
        grid.head=lambda:gp.load(reader.head)
        grid.expected=grid.head()
        grid.kinetic_retry=False
        grid._failed_domains=()
        return grid

    def cold(self,cp):
        point=gem_conditions.point_at(self.schedule,cp.manifest['clock_s'])
        reader=RollingStore(cp.directory.parent)
        grid=self.grid(point,reader)
        gp.cold(self.world,grid,cp)
        print('READBACK',cp.manifest['id'],cp.manifest['clock_s'],flush=True)

    def step(self,parent,end,nodes=1):
        start=parent.manifest['clock_s']
        dt=end-start
        stage=next(r for r in self.schedule if start<r['end_s'])
        require(0<dt<=rm_throughflow.HALF_YEAR and end<=stage['end_s']
                and nodes in (1,2,4,8,16),'Invalid trial step or boundary')
        key=(parent.manifest['id'],end,nodes)
        if key in self.steps:
            return self.steps[key]
        directory=self.work/fingerprint(dict(model=VERSION,key=key))
        require(isolated(directory)==directory,'Redirected trial directory')
        reader=RollingStore(directory/'checkpoints')
        if directory.exists():
            if (directory/'rejected.json').exists():
                failure=gp.load(directory/'rejected.json')
                require(failure['parent']==key[0] and failure['end_s']==end and
                        failure['nodes']==nodes,'Different numerical rejection')
                self.rejections.append(failure)
                raise Rejected(failure['error'])
            receipt=gp.load(directory/'receipt.json')
            cached,damaged=reader.recover()
            require(not damaged and cached is not None and receipt['model']==VERSION
                    and receipt['start_s']==start and receipt['end_s']==end
                    and receipt['nodes']==nodes and receipt['parent']==key[0]
                    and receipt['checkpoint']==cached.manifest['id']
                    and cached.manifest['clock_s']==end and cached.manifest['parent']==key[0]
                    and receipt['sha256']==gp.hashfile(cached.directory/'manifest.json')
                    and gp.hashfile(reader.root/key[0]/'manifest.json')==
                    gp.hashfile(parent.directory/'manifest.json'),'Invalid cached trial')
            it=gp.load(cached.directory/'interval.json')
            feedback=gp.load(cached.directory/'feedback.json')
            gp.verify_interval_clock(self.plan,it)
            require(it['point']==stage['point'] and it['bath']==stage['bath']
                    and receipt['bath']==stage['bath'] and receipt['calls']==feedback['amr_native_calls']
                    and math.isfinite(receipt['seconds']) and receipt['seconds']>0
                    and it['parent']==key[0] and feedback['peak_local_fraction']<=1
                    and it['start_s']==start and it['end_s']==end
                    and (start==stage['start_s'] or (it.get('outer_trial')==VERSION
                    and it['renewal']['window']['nodes']==nodes)), 'Wrong cached interval')
            self.steps[key]=cached
            self.costs.append(receipt)
            print('REUSE',cached.manifest['id'],flush=True)
            return cached
        gp.check_step_space(self.work)
        reader.root.mkdir(parents=True)
        src=parent.directory
        shutil.copytree(src,reader.root/src.name)
        store(reader.head,encode([dict(id=src.name,sha256=gp.hashfile(src/'manifest.json'))]))
        cp,damaged=reader.recover()
        require(not damaged and cp.manifest==parent.manifest,'Changed trial parent')
        point=gem_conditions.point_at(self.schedule,start)
        source=self.grid(point,reader)
        target=source if stage.get('point')==point else self.grid(stage.get('point'),reader)
        target.step_end_requested=dt
        target.renewal_enabled=True
        win=None
        if start>stage['start_s'] and source is target:
            win=rm_throughflow.Residence(dt/nodes,nodes)
        self.world.records.clear()
        print('PROPOSE',src.name,start,end,nodes,flush=True)
        tick=monotonic()
        with TemporaryDirectory(dir=directory) as tmp,_trial_driver():
            d=Path(tmp)
            try:
                it=target.advance(self.world,cp,stage,end,d,prior=source,window=win)
            except (ValueError,RuntimeError) as exc:
                if gem_coupling_clock.permanent_failure(exc):
                    raise
                failure=dict(parent=key[0],end_s=end,nodes=nodes,seconds=monotonic()-tick,
                             error=str(exc)[:1000])
                store(directory/'rejected.json',encode(failure))
                self.rejections.append(failure)
                raise Rejected(str(exc)) from exc
            gp.verify_interval_clock(self.plan,it)
            gem_faces.save(d/'state',target.endpoint_faces,target.model['shape_zyx'])
            result=gp.commit(reader,target,d,it)
        result.verify()
        seconds=monotonic()-tick
        report=gp.load(result.directory/'feedback.json')
        require(result.manifest['parent']==src.name and result.manifest['clock_s']==end
                and report['peak_local_fraction']<=1,'Unverified trial step')
        summary=dict(model=VERSION,parent=src.name,checkpoint=result.manifest['id'],
                     start_s=start,end_s=end,nodes=nodes,seconds=seconds,
                     calls=report['amr_native_calls'],bath=stage['bath'],
                     sha256=gp.hashfile(result.directory/'manifest.json'))
        store(directory/'receipt.json',encode(summary))
        self.costs.append(summary)
        print('CANDIDATE',json.dumps(summary),flush=True)
        self.steps[key]=result
        return result

    def quarters(self,days,nodes):
        """Optional fixed-endpoint cross-check. No clock selection or extrapolation."""
        t=self.first.manifest['clock_s']
        dt=days*DAY
        stage=next(s for s in self.schedule if s['end_s']>t)
        end=step_clock.capped_end(t,dt,rm_throughflow.HALF_YEAR)
        parts=step_clock.partition(t,end,4)
        require(4*self.limits['minimum_s']<=dt<=rm_throughflow.HALF_YEAR
                and all(b-a>=self.limits['minimum_s'] for a,b in zip(parts,parts[1:]))
                and t>stage['start_s'] and end<=stage['end_s']
                and not any(t<v<end for v in self.snapshots),'Invalid fixed check interval')
        grid=self.grid(stage['point'],RollingStore(self.first.directory.parent))
        path=self.work/'quarters.json'
        require(not path.exists(),'Fixed check already recorded')

        def chain(endpoints):
            parent=self.first
            result=[]
            for endpoint in endpoints:
                parent=self.step(parent,endpoint,nodes)
                result.append(parent)
            return tuple(result)

        halves=chain(parts[2::2])
        quarters=chain(parts[1:])
        result=compare(self.first,halves,quarters[:2],quarters[2:],grid.g,grid.reference)
        for cp in (halves[-1],quarters[-1]):
            self.cold(cp)
        result.update(complete=True,seed=self.first.manifest['id'],request=self.root.name,
                      start_s=t,end_s=end,version=VERSION,policy=asdict(RULES),readback=True,
                      mode='two_vs_four',edges=self.costs)
        store(path,encode(result))
        print('FIXED',days,result['passed'],result['issues'],flush=True)
        return result

    def verify(self,days,nodes,windows,cuts):
        require(type(windows) is int and windows>0 and type(cuts) is int and cuts>=0,
                'Invalid trial budget')
        clock=control.Clock(days*DAY)
        cp=self.first
        start=cp.manifest['clock_s']
        audit=dict(request=self.root.name,seed=cp.manifest['id'],start_s=start,
                   manifest_sha256=gp.hashfile(cp.directory/'manifest.json'),
                   version=VERSION,policy=asdict(RULES),requested_days=days,nodes=nodes,
                   snapshots=self.snapshots,windows=windows,max_cuts=cuts,attempts=[],selected=[],
                   accepted_s=start,complete=False)
        path=self.work/'comparison.json'
        require(not path.exists(),'Comparison already recorded. Use a new workspace')

        def propose(origin,end):
            return self.step(origin,end,nodes)

        def save():
            cost=sum(r['seconds'] for r in self.costs+self.rejections)
            accepted=(audit['accepted_s']-start)/DAY
            audit.update(edges=self.costs,rejections=self.rejections,solver_seconds=cost,
                         calls=sum(r['calls'] for r in self.costs),calls_complete=not self.rejections,
                         seconds_per_day=cost/accepted if accepted else None)
            store(path,encode(audit))

        while len(audit['selected'])<windows and cp.manifest['clock_s']<self.schedule[-1]['end_s']:
            t=cp.manifest['clock_s']
            stage=next(s for s in self.schedule if s['end_s']>t)
            boundary=min([stage['end_s']]+[s for s in self.snapshots if s>t])
            before=gp.load(cp.directory/'feedback.json')
            grid=self.grid(stage['point'],RollingStore(cp.directory.parent))
            wanted=clock.seconds
            event=None
            if t==stage['start_s']:
                q=stage.get('inlet_flow_m3_s',grid.initial['boundary']['inlet_flow_m3_s'])
                wanted=min(wanted,passage_time(before['pore_after_m3'],q,self.limits))
                event='feed_switch'
            end=aligned_pair(t,boundary,wanted,self.limits,retry_end=clock.retry_end)
            if end is None:
                audit['stopped']='Half-step would violate the native minimum'
                break
            if end==boundary:
                event=event or 'boundary'
            if end-t!=clock.seconds:
                clock=control.Clock(end-t,cuts=clock.cuts)

            def inspect(origin,candidate):
                current=gp.load(candidate.directory/'feedback.json')
                prev=gp.load(origin.directory/'interval.json')
                if prev['duration_s']==0:
                    return 'initial'
                with np.load(origin.directory/'trial.npz') as a,np.load(candidate.directory/'trial.npz') as b:
                    return control.change_event(a['reaction_delta_mol'].sum(0),b['reaction_delta_mol'].sum(0),
                        float(grid.g['voxel_m3'])/grid.reference.vm,clock.seconds,prev['duration_s'],
                        current['after']['effective_K_m2']/before['after']['effective_K_m2'])

            def assess(*states):
                return compare(*states,grid.g,grid.reference)

            try:
                winner,next_clock,report=control.select(clock,cp,t,propose,inspect,assess,event,end=end)
            except Rejected as exc:
                report=dict(reason='numerical',issues=[str(exc)[:1000]],passed=False)
                winner,next_clock=None,clock.shorter(t,end)
            report.update(clock=asdict(clock),parent=cp.manifest['id'],start_s=t,end_s=end)
            audit['attempts'].append(report)
            print('COMPARE',t,end,report['reason'],report['passed'],report.get('issues'),flush=True)
            if winner is not None:
                require(winner.manifest['clock_s']==end,'Different selected endpoint')
                self.cold(winner)
                cp=winner
                audit['accepted_s']=end
                audit['selected'].append(dict(id=cp.manifest['id'],end_s=end,
                                              next_clock=asdict(next_clock),readback=True))
            elif next_clock.cuts>cuts:
                audit['stopped']='Comparison budget exhausted'
                break
            clock=next_clock
            save()
        audit['complete']=len(audit['selected'])==windows
        save()
        return audit


def execute(seed,work,days,nodes=1,windows=1,cuts=6,quarter_check=False):
    from mpi4py import MPI
    from geochemistry.v250.rm_ht_ct import HydrothermalWorld
    seed,work=isolated(seed),isolated(work)
    require(work.is_dir(),'Create a private output directory first')
    world=HydrothermalWorld(MPI.COMM_WORLD)
    world.ordered_storage='auto'
    with TemporaryDirectory(dir=work) as tmp,chdir(tmp):
        if world.rank:
            world.serve()
            return
        try:
            with world.activate():
                study=Trial(world,seed,work)
                if quarter_check:
                    require(windows==1,'Fixed comparisons require one window')
                    return study.quarters(days,nodes)
                return study.verify(days,nodes,windows,cuts)
        finally:
            world.dispatch('stop')


