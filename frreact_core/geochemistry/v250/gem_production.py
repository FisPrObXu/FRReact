"""One persistent communicator per CT request. Only the checkpoint HEAD advances time."""
from dataclasses import replace
import gzip
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import shutil
import numpy as np

from . import gem_design,gem_conditions,gem_access
from .capacity_extension import ReactionOwners
from .common_feedback import close_grid,resource_delta
from time import perf_counter
from .ct_contact import native_brief,summary,unpack_native,write_native,rejection_message
from .ct_inlet import CTParent,put
from .ct_verification_store import load,hashfile,physical_rows
from .gem_common import GemGrid
from .gem_physical import trace_weights,project_traces
from .gem_ct_batch import Audit
from .gem_nested import Contact,Ledger
from .gem_node import GemNode,domain_key
from .gem_system import require,fingerprint,register,verified,digest,check_node
from .runtime_checkpoint import Checkpoint,RollingStore
from .petsc_coupling import LinearDivergence
from . import gem_numerics as controls
from . import step_clock


MEMORY_REUSE_DEFAULT_MAX_ROWS=256


class GrowthRejection(ValueError):
    """A rejected trial eligible for the adaptive doubling counter."""


class RepeatedDualDivergence(GrowthRejection):
    """All rejected contacts diverged in the first three native solves."""


def contact_failure(errors):
    # The volume tag alone also covers unrelated exceptions in Contact.solve.
    unresolved = 'Unresolved shared volume. Reject this trial and retain the parent.'
    if errors and all(history==[['volume',unresolved]] for _,_,_,history in errors):
        return GrowthRejection(rejection_message(errors))
    def repeated_aia(history, code):
        return len(history) >= 3 and all(
            isinstance(row,(list,tuple)) and len(row)==3 and row[0]=='AIA'
            and isinstance(row[2],str) and code in row[2]
            for row in history[:3])

    # One contact with a repeatedly singular native solve is enough to reject
    # a growth trial, even if other cells also failed their volume search. Keep
    # the entire rejection report. Only save_growth can arm a hold, after
    # two failures at the same duration with accepted half steps.
    if any(repeated_aia(history,'GEM_run (4) E07IPM:') for _,_,_,history in errors):
        return GrowthRejection(rejection_message(errors))
    repeated = all(repeated_aia(history,'W14IPM:') for _,_,_,history in errors)
    return (RepeatedDualDivergence if repeated else ValueError)(rejection_message(errors))


def locate_contact_failure(folder, exc):
    """Point to the durable files only after the temporary files were copied."""
    report = folder/'native-rejected.json'
    if not isinstance(exc, ValueError) or not report.is_file():
        return
    try:
        rows = load(report)
        if not rows or str(exc) != rejection_message(rows):
            return
        cell, domain = rows[0][:2]
        inputs = next((f.name for f in sorted(folder.glob('native-*-contacts.json'))
                       if any(j[:2]==[cell,domain] for j in load(f))), None)
    except (OSError, ValueError, TypeError, IndexError, KeyError):
        # Diagnostic file problems must not mask the original retry decision.
        return
    exc.args = (rejection_message(rows,report=f'{folder.name}/{report.name}',inputs=inputs),)


GROWTH_FILE = 'adaptive-growth.json'
HOLD_STEPS = 4
CAP_WINDOWS = (HOLD_STEPS, 2*HOLD_STEPS, 4*HOLD_STEPS)


def growth_state(cp, duration, *, maximum=None):
    """Read the committed countdown and its original window, if known."""
    if GROWTH_FILE not in cp.manifest.get('artifacts', {}):
        return None, 0
    record=json.loads(cp.read_artifact(GROWTH_FILE))
    count=record.get('remaining')
    legacy=record.get('schema')=='frreact.dual-growth/1'
    window=0 if legacy else record.get('window')
    require((legacy or (record.get('schema')=='frreact.dual-growth/2'
                        and type(window) is int and window in CAP_WINDOWS
                        and (maximum is None or 2*duration==maximum)))
            and record.get('duration_s')==duration and type(count) is int
            and 0<=count<=(window or HOLD_STEPS), 'Invalid adaptive growth state')
    return count, window


def growth_hold(cp, duration):
    return growth_state(cp,duration)[0]


def save_growth(folder, previous, hold, accepted, rejected, *, maximum=None, window=0):
    """Remember the failed duration only when the next doubling would retry it."""
    # A cap can turn a doubling into a smaller increase. Count its accepted
    # half as a first strike only. Never transfer a hold across durations.
    capped = (maximum is not None and rejected == maximum == 2*accepted
              and accepted < previous < maximum)
    if capped:
        hold=None
        window=0
    elif previous!=accepted:
        return
    if rejected==2*accepted:
        remaining=0 if hold is None else HOLD_STEPS
        # Extend only after the full previous wait and another failed probe
        # at the ceiling. A legacy zero cannot establish a completed wait.
        if rejected==maximum and hold==0:
            remaining=min(CAP_WINDOWS[-1], 2*window or HOLD_STEPS)
            window=remaining
        else:
            window=0
    elif hold and rejected is None:
        remaining=hold-1
    else:
        return
    record=dict(schema='frreact.dual-growth/1',duration_s=accepted,remaining=remaining)
    if window:
        record.update(schema='frreact.dual-growth/2',window=window)
    put(folder/GROWTH_FILE,record)


def archive_linear_failure(folder, exc):
    """Retain the failed linear system separately from all restartable state."""
    path = folder/(exc.archive_key+'-rejected.npz')
    a, record = exc.matrix, exc.record
    with path.open('xb') as stream:
        np.savez_compressed(stream, indptr=a.indptr, indices=a.indices, data=a.data,
                            shape=a.shape, rhs=exc.rhs, original_rhs=exc.original_rhs,
                            rejected_estimate=exc.estimate, ownership=record['ownership'])
    return dict(file=path.name, sha256=hashfile(path), reasons=exc.reasons,
                iterations=exc.iterations, completed_corrections=len(record.get('trace', [])),
                **{key:record[key] for key in ('equation','ksp','pc','rtol','atol','max_it','ranks')})


archive_darcy_failure = archive_linear_failure  # Used by archived pressure checks.


def memory_reuse_policy(rows):
    """Select memory-reuse validation without changing persisted requests.

    The large-step fast path stays opt-in until multi-rank shadow validation is
    accepted. Auto mode keeps validated memory reuse only for small steps and
    falls back to the distributed cold readback above the row limit.
    """
    rows=int(rows)
    require(rows>=0,'Invalid native row count')
    selector=(os.environ.get('FRREACT_MEMORY_REUSE') or 'auto').strip().lower()
    require(selector in ('auto','memory','cold'),
            'FRREACT_MEMORY_REUSE must be auto, memory or cold')
    raw_limit=os.environ.get('FRREACT_MEMORY_REUSE_MAX_ROWS')
    if raw_limit is None or not raw_limit.strip():
        max_rows=MEMORY_REUSE_DEFAULT_MAX_ROWS
    else:
        try:
            max_rows=int(raw_limit,10)
        except ValueError as exc:
            raise ValueError('FRREACT_MEMORY_REUSE_MAX_ROWS must be an integer') from exc
        require(max_rows>=0,'FRREACT_MEMORY_REUSE_MAX_ROWS must be non-negative')
    if selector=='memory':
        enabled=True; reason='forced_memory'
    elif selector=='cold':
        enabled=False; reason='forced_cold'
    else:
        enabled=rows<=max_rows
        reason=None if enabled else 'policy_row_limit'
    return dict(selector=selector,enabled=enabled,rows=rows,max_rows=max_rows,
                reason=reason,threshold_exceeded=rows>max_rows)


FILM_CLOSURE='class-volume-closure/1'


class Grid(CTParent):
    def split(self,material,*,resolved=True):
        if self.model.get('chemistry_engine')!='PhreeqcRM':
            return super().split(material)
        from .interface_domains import Layout
        from .rm_ht_ct import film_support
        total,site=film_support(material,self.inp['target'])
        if resolved:
            from .class_material import resolved_volume
            site=resolved_volume(site,material.volume[:,self.inp['target']])
        return Layout.create(total,site,self.g['wall_area_m2'],**self.initial['film_settings'])

    def __init__(self,plan,point=None):
        gem_access.policy(plan)
        if 'mineral_kinetics' in plan:
            from .gem_rates import policy
            policy(plan)
        self.point = point
        self.transition = None
        self.p = plan
        self.model = plan['model']
        self.initial = plan['initial']
        self.inp = plan['physical']
        self.table = plan['table']
        self.flow = plan['flow']
        self.g,self.labels,self.reference = gem_design.geometry(plan)
        self.target = int(self.g['film_label'])
        self.site = self.inp['target']
        self.keys = self.model['components']
        self.phases = self.model['phases']
        self.dissolve = self.model['dissolution_only']
        self.mass = gem_design.water_species(self.table)['mass_kg_mol']
        self.vectors = {}
        for k,w in plan['waters'].items():
            require(set(w['inventory'])<=set(self.keys[1:]) and abs(w['charge_mol_eq'])<1e-12,'Invalid liquid')
            self.vectors[k] = np.array([w['free_water_mol']]+[w['inventory'].get(i,0.) for i in self.keys[1:]])/(1000*w['solution_m3'])
        self.layout = self.split(self.reference)
        self.last_advance_timing = None
        self.last_close_timing = None

    def prepare_hydraulics(self):
        super().prepare_hydraulics()
        if self.model.get('chemistry_engine')=='PhreeqcRM' and 'precipitation' in self.model:
            self.placement=self.placement.with_body_growth(self.reference)

    def prepare(self,world):
        if not hasattr(self,'placement'):
            super().prepare(world)

    def check_head(self):
        require(self.head()==self.expected,'Parent changed during reaction')

    def contact(self,old,aq,interval,*,plan=None):
        self.reaction_delta = None
        self.parent = interval['parent']
        self.end = interval['end_s']
        self.material = replace(self.reference,stock=old['solid_mol'])
        self.layout = layout = self.split(self.material,resolved=interval.get('parent_support')==FILM_CLOSURE)
        self.old = dict(old,pore_m3=self.material.pore())
        from .gem_ct_feedback import contact_owners
        from .gem_amr import VERSION as AMR
        self.dry_films=None
        if self.p.get('mineral_kinetics',{}).get('integrator')==AMR:
            self.dry_films=np.setdiff1d(self.split(self.reference).cells,layout.cells,assume_unique=True)
        self.shared = contact_owners(self.material,layout,self.target,self.dry_films).shared_body_capacity()
        self.aq = aq
        initial_water = gem_design.initial_water_key(self.model, self.p['waters'])
        self.dose = (aq[:,0]*self.mass if self.end
                     else layout.volume_m3/self.p['waters'][initial_water]['solution_m3'])
        require((self.dose>0).all() and (aq>=0).all() and np.isfinite(aq).all(),'Invalid transported amount')
        axes = self.keys[1:] if self.end else self.p['waters'][initial_water]['inventory']
        partitions = gem_design.groups(self.material,layout,self.shared,self.initial,self.table,axes)
        self.groups = {gem_design.partition_name(key):np.array(rows) for key,rows in partitions.items()}
        require(set(self.groups)<=set(self.p['systems']),'Missing native partition')
        if self.model.get('chemistry_engine')=='PhreeqcRM':
            from .rm_ht_ct import PointContact
            return PointContact(self,interval,plan=plan)
        if gem_design.aqueous_initialization(self.p):
            if not self.end:
                from .gem_initial import AqueousInitial
                return AqueousInitial(self, interval)
            require(self.parent is not None and interval['start_s'] >= 0 and
                    self.end - interval['start_s'] == interval['duration_s'] > 0,
                    'Mineral contact requires a parent and positive elapsed time')
        if 'mineral_kinetics' in self.p:
            from .gem_kinetic_contact import KineticContact
            return KineticContact(self,interval)
        native = Native(self,interval)
        if 'mineral_access' in self.p:
            access = gem_access.exposure(self.p, interval['duration_s'])
            native.shared = gem_access.limit(self.shared, access['fraction'])
            native.reference['mineral_access'] = access
        return native

    def switch_geometry(self,prior,old,layout):
        """Revalue the unchanged solid inventory at the new point before chemistry."""
        m=replace(self.reference,stock=old['solid_mol'])
        previous=replace(prior.reference,stock=old['solid_mol'])
        require(self.phases==prior.phases and self.keys==prior.keys and
                np.array_equal(m.initial_stock,previous.initial_stock) and
                np.array_equal(self.placement.capacity_m3,prior.placement.capacity_m3),
                'Different inventory or throat capacity on T/P switch')
        current=self.split(m)
        require(np.array_equal(current.cells,layout.cells) and
                np.array_equal(current.film_ids,layout.film_ids),'T/P switch changes interface identities')
        dv=m.vm-previous.vm
        balance=m.pore()-previous.pore()+m.stock@dv
        require((abs(balance)<=96*np.finfo(float).eps*m.volume).all(),
                'Thermal and pressure volume balance failed')
        # Validate the prior Darcy state using its own point and imposed rate.
        prior.data['target_inlet_m3_s']=self.feedback.get('inlet_flow_m3_s',
                                           prior.initial['boundary']['inlet_flow_m3_s'])
        from transport_runtime.advance import archived_hydraulics
        _,before,_,_=archived_hydraulics(prior,previous,layout,old['throat_mol'],self.feedback['after'])
        changed=dict(from_K=prior.table['T_K'],from_Pa=prior.table['P_Pa'],
                     to_K=self.table['T_K'],to_Pa=self.table['P_Pa'],
                     parent_pore_m3=layout.volume_m3.sum(),
                     pore_change_m3=(current.volume_m3-layout.volume_m3).sum(),
                     solid_change_m3=(m.stock.sum((0,1))*dv).tolist(),
                     throat_fill_change_m3=(self.placement.volume(old['throat_mol'])-
                                            prior.placement.volume(old['throat_mol'])).sum())
        return layout,before,changed

    def advance(self,world,cp,stage,end,directory,prior=None,window=None,time_plan=None):
        advance_start=perf_counter()
        resources_before=world.dispatch('resources')
        phases={}
        phase_start=advance_start
        active_phase='prepare'
        def elapsed(name):
            nonlocal phase_start
            now=perf_counter()
            phases[name]=phases.get(name,0.)+now-phase_start
            phase_start=now
        try:
            active_phase='prepare'
            self.prepare(world)
            elapsed('prepare')
            active_phase='setup'
            self.transition = None
            renewal=None
            default = self.initial['boundary']['inlet_flow_m3_s']
            q = stage.get('inlet_flow_m3_s',default)
            require(np.isfinite(q) and q>0,'Invalid stage discharge')
            self.data['target_inlet_m3_s'] = q
            elapsed('setup')
            if cp is None:
                active_phase='initialize'
                throat_count = len(self.placement.phases)
                require(throat_count > 0, 'CT throat placement has no active phases')
                old = dict(solid_mol=self.reference.stock,
                           throat_mol=np.zeros((self.layout.n_mobile,throat_count)),
                           pressure_Pa=np.full(self.layout.n_mobile,self.table['P_Pa']))
                self.layout = self.split(self.reference)
                initial_water = gem_design.initial_water_key(self.model, self.p['waters'])
                initial_bath = gem_design.initial_bath_key(self.model, self.p['waters'])
                aq = self.vectors[initial_water]*(1000*self.layout.volume_m3[:,None])
                start,parent,bath,flux = 0,None,initial_bath,{}
                elapsed('initialize')
            else:
                active_phase='load_parent'
                self.feedback = load(cp.directory/'feedback.json')
                start,parent,bath = cp.manifest['clock_s'],cp.manifest['id'],stage['bath']
                with np.load(cp.directory/'trial.npz') as data:
                    old = {k:data[k] for k in ('solid_mol','throat_mol','pressure_Pa','storage_mol','volume_m3')}
                source = prior if prior is not None else self
                material = replace(source.reference,stock=old['solid_mol'])
                layout = source.split(material,resolved=cp.manifest['metadata'].get('storage_support')==FILM_CLOSURE)
                require(np.array_equal(old['volume_m3'],layout.volume_m3),'Wrong pore volumes')
                elapsed('load_parent')
                if source is not self:
                    active_phase='point_switch'
                    source.prepare(world)
                    self.transition=self.switch_geometry(source,old,layout)
                    source.data['target_inlet_m3_s']=q
                    elapsed('point_switch')
                active_phase='hydraulics'
                graph,_,_,_ = source.hydraulics(material,layout,old['throat_mol'])
                elapsed('hydraulics')
                active_phase='transport'
                if time_plan is not None:
                    require(time_plan.start_s==start and time_plan.end_s==end
                            and time_plan.boundary_s<=stage['end_s'],'Wrong planned CT interval')
                self.p['interval_s'] = time_plan.duration_s if time_plan else end-start
                fixed=self.p.get('coupling_clock')
                if window is not None:
                    require(source is self and not fixed and self.model.get('chemistry_engine')=='PhreeqcRM'
                            and self.feedback['bath']==bath and 'passage' not in self.p['mineral_kinetics'],
                            'Invalid renewal stage')
                    flux=dict(accepted_s=0)
                elif fixed:
                    require(end-start==fixed['interval_s'],'Unexpected fixed coupling interval')
                    aq,flux = self.move(graph,layout,old['storage_mol'],bath,
                                        substeps=fixed['transport_substeps'])
                else:
                    aq,flux = self.move(graph,layout,old['storage_mol'],bath)
                flux.pop('accepted_s')
                if window is None and 'wetted' in self.p.get('mineral_kinetics',{}):
                    from .gem_throughflow import delivery
                    flux['throughflow']=delivery(self,graph,flux,end-start)
                    if 'passage' in self.p['mineral_kinetics']:
                        from .gem_coupling_clock import check_delivery
                        check_delivery(self.p['mineral_kinetics']['passage'],flux['throughflow'])
                elapsed('transport')
            active_phase='contact_setup'
            interval = dict(start_s=start,end_s=end,duration_s=end-start,parent=parent,bath=bath,
                            solution=self.p['waters'][bath]['system'],transport=flux)
            if time_plan is not None:
                interval['time_plan']=time_plan.receipt()
            if self.model.get('chemistry_engine')=='PhreeqcRM':
                interval['parent_support']=(cp.manifest['metadata'].get('storage_support','signed/1')
                                            if cp else FILM_CLOSURE)
                interval['storage_support']=FILM_CLOSURE
            if q!=default:
                interval['inlet_flow_m3_s']=q
            if self.point:
                interval['point']=self.point
            if self.transition:
                interval['point_change']=self.transition[2]
            if window is None:
                if end and 'residence' in self.model and self.model.get('chemistry_engine')=='PhreeqcRM':
                    from .rm_precipitation import SITE_RULE
                    interval['site_rule']=SITE_RULE
                np.savez_compressed(directory/'contact.npz',aq=aq,solid_mol=old['solid_mol'])
                put(directory/'interval.json',interval)
                contact = self.contact(old,aq,interval)
                elapsed('contact_setup')
                active_phase='native_execute'
                contact.execute(world,directory/'reaction')
                elapsed('native_execute')
                active_phase='native_readback'
                state = contact.readback(world,directory/'reaction')
                elapsed('native_readback')
            else:
                from .rm_cycle_contact import integrate
                active_phase='renewal'
                state,renewal=integrate(world,self,old,interval,directory/'reaction',window=window,
                                        graph=graph,layout=layout)
                np.savez_compressed(directory/'contact.npz',aq=self.aq,solid_mol=old['solid_mol'],
                                    throat_mol=old['throat_mol'],storage_mol=old['storage_mol'])
                put(directory/'interval.json',interval)
                elapsed('renewal')
                for phase,seconds in renewal.timings.items():
                    phases[phase]=phases.get(phase,0.)+seconds
                    phases['renewal']-=seconds
            active_phase='post_native'
            self.endpoint_faces=None
            # A manual field export can target either rolling generation. Keep
            # the already computed final faces with that exact physical state.
            self.retain_faces=(end==0 or end==stage['end_s']
                               or self.model.get('scope')=='CT_PRODUCTION')
            elapsed('post_native')
            lifecycle=dict(phases=dict(phases),resources_before=resources_before,
                           advance_to_close_s=perf_counter()-advance_start)
            active_phase='close_grid'
            try:
                timing_record=close_grid(world,self,state,directory/'reaction',directory/'state',
                                         interval=interval,lifecycle=lifecycle,renewal=renewal)
            finally:
                self.retain_faces=False
            elapsed('close_grid')
            active_phase='done'
            self.last_close_timing=timing_record
            resources_after=timing_record.get('resources_close_after')
            self.last_advance_timing=dict(
                failed=False,phases=dict(phases),total_s=perf_counter()-advance_start,
                resources_before=resources_before,resources_after=resources_after,
                resource_delta=resource_delta(resources_before,resources_after),
                close_grid_s=phases.get('close_grid',0.),
                native_s=phases.get('native_execute',0.)+phases.get('native_readback',0.),
                transport_s=phases.get('transport',0.),
                restore_s=timing_record.get('restore_timing',{}).get('seconds'))
            return interval
        except Exception:
            now=perf_counter()
            partial=dict(phases)
            partial[active_phase]=partial.get(active_phase,0.)+now-phase_start
            resources_after=world.dispatch('resources')
            self.last_advance_timing=dict(
                failed=True,failed_phase=active_phase,phases=partial,
                total_s=now-advance_start,resources_before=resources_before,
                resources_after=resources_after,
                resource_delta=resource_delta(resources_before,resources_after))
            raise

class Native(GemGrid):
    def __init__(self,p,interval):
        self.bath=interval['bath']
        self.parent = p
        self.shared,self.dose,self.aq,self.rows = p.shared,p.dose,p.aq,p.groups
        self.site,self.phases,self.dissolve = p.site,p.phases,p.dissolve
        self.reference = dict(scope='CT_PRODUCTION',engine='GEMS3K',parent=p.parent,chemical_s=p.end,
                              accepted_s=0,request=p.model['request'],interval=fingerprint(interval))
        self.sources = {g:p.p['systems'][g]['binding']['sha256'] for g in self.rows}
        self._memory_cache = None
        self._memory_fallback_reason = None
        self._memory_policy = None

    def iron_projection(self):
        p=self.parent
        require(p.end and 'Fe' in p.keys and not p.p['waters'][self.bath]['inventory'].get('Fe'),
                'Unexpected iron washout')
        self.reference['aqueous_iron']='native-xDC'

    def _phosphorus_projection(self,archive=None):
        """Unfed reactive P can remain in solution after its solid host is depleted."""
        p=self.parent
        if archive is not None and 'aqueous_phosphorus' not in archive:
            require('unhosted_phosphorus' not in archive,'Missing phosphorus projection')
            return  # Original archives used the native phase subtotal.
        enabled=(p.end and 'P' in p.keys and controls.trace_transport(p.p)
                 and not p.p['waters'][self.bath]['inventory'].get('P'))
        if archive is not None:
            require(enabled and archive['aqueous_phosphorus']=='native-xDC',
                    'Unexpected phosphorus washout')
        if enabled:
            self.reference['aqueous_phosphorus']='native-xDC'
            if archive is None or 'unhosted_phosphorus' in archive:
                require(archive is None or archive['unhosted_phosphorus']=='transported-v1',
                        'Unexpected unhosted phosphorus policy')
                self.reference['unhosted_phosphorus']='transported-v1'

    def execute(self,world,folder):
        from .gem_washout import select
        if self.parent.end and 'Fe' in self.parent.keys and not self.parent.p['waters'][self.bath]['inventory'].get('Fe'):
            self.iron_projection()
        self._phosphorus_projection()
        self._memory_cache=None
        self._memory_fallback_reason=None
        self._memory_policy=None
        try:
            with TemporaryDirectory(dir=folder.parent) as tmp:
                selected=select(self,Path(tmp))
                _solve_native(selected,self,world,folder)
        except BaseException:
            self._memory_cache=None
            raise

    def readback(self,world,folder):
        result = self._readback_exposed(world,folder)
        if 'mineral_access' in getattr(self, 'reference', {}):
            total = gem_access.restore(self.parent.shared.stock, self.shared.stock, result[0])
            self.parent.reaction_delta = result[0] - self.shared.stock
            return (total, *result[1:])
        return result

    def _readback_exposed(self,world,folder):
        started=perf_counter()
        reason=None
        if getattr(self,'_memory_cache',None) is not None:
            try:
                return self._readback_fast(world,folder)
            except BaseException as exc:
                reason=f'{type(exc).__name__}: {exc}'
                self._memory_fallback_reason=reason
                self._memory_cache=None
        result=self._readback_cold(world,folder)
        if isinstance(result,tuple) and len(result)==6:
            stock,liquid,vs,ph,checks,timing=result
            policy=dict(getattr(self,'_memory_policy',None) or {})
            if reason is not None:
                reason_kind='validation'; policy_cold=False
            elif policy.get('enabled') is False:
                reason_kind=policy.get('reason') or 'policy_cold'; policy_cold=True
            else:
                reason_kind='no_cache'; policy_cold=False
            timing=dict(timing,memory_reuse=dict(
                mode='cold',fallback_reason=reason,reason_kind=reason_kind,
                policy=policy,policy_cold=policy_cold,
                persisted_summary_verified=True,node_snapshot_verified=True,
                reaction_and_volume_audit=True,spatial_ledger_verified=True,
                cold_fallback=reason is not None,seconds=float(timing.get('seconds',0.))))
            return stock,liquid,vs,ph,checks,timing
        return result

    def _readback_cold(self,world,folder):
        from .gem_washout import select
        controls=load(folder/'chemical.json')['controls']
        self._phosphorus_projection(controls)
        if 'aqueous_iron' in controls:
            self.iron_projection()
        with TemporaryDirectory(dir=folder.parent) as tmp:
            selected=self
            if 'empty_basis' in controls or 'aqueous_washout' in controls:
                legacy='aqueous_policy' not in controls and 'empty_basis' not in controls
                selected=select(self,Path(tmp),legacy=legacy)
            return GemGrid.readback(selected,world,folder)

    def _readback_fast(self,world,folder):
        started=perf_counter()
        cache=self._memory_cache
        require(cache is not None,'Missing in-memory reaction state')
        folder=Path(folder)
        require(cache.get('folder')==str(folder.resolve()),'Memory cache folder mismatch')
        p=self.parent
        meta=load(folder/'chemical.json')
        require(isinstance(meta,dict) and isinstance(meta.get('controls'),dict),'Invalid native summary')
        self._phosphorus_projection(meta['controls'])
        if 'aqueous_iron' in meta['controls']:
            self.iron_projection()
        require(_memory_state_digest(self)==cache['state_key'],'Memory cache state changed')
        selected_reference=cache['selected_reference']; selected_sources=cache['selected_sources']
        require(meta==cache['meta'],'Changed native summary')
        require(meta.get('row_encoding')=='canonical-jsonl-v1','Missing canonical row encoding')
        require(meta.get('controls')==selected_reference and meta.get('sources')==selected_sources,
                'Changed native controls or sources')
        sub=folder/'native'
        require(sub.is_dir(),'Missing native folder')
        require(load(sub/'parent.json')==selected_reference,'Changed reaction parent')
        native_summary=sub/'chemical.json'; require(native_summary.is_file(),'Missing native summary')
        require(meta.get('native')==hashfile(native_summary),'Changed native summary digest')
        reports=load(native_summary)
        require(reports==meta.get('reports')==cache['reports'],'Changed native summary')
        selected_rows=cache['selected_rows']
        require(set(reports)==set(selected_rows)==set(cache['groups']),'Missing or extra native partition')
        require(_cache_integrity(cache)==cache.get('integrity'),
                'Changed in-memory validated response')
        for group,ids in selected_rows.items():
            gc=cache['groups'][group]
            b=gc['binding']
            require(isinstance(b,dict) and isinstance(b.get('entry'),str) and
                    isinstance(b.get('sha256'),str),'Invalid native binding')
            require(b['sha256']==reports[group].get('system'),'Changed native binding digest')
            entry=Path(b['entry']).resolve()
            require(entry.is_file() and entry.is_relative_to(sub.resolve()),
                    'Changed native binding path')
            binding_system,_=verified(b)
            require(binding_system==b['system'],'Changed native binding content')
            require(gc['identity_expect'].get('system_sha256')==b['sha256'],
                    'Changed native identity binding')
            report=gc['report']
            require(report==reports[group] and report.get('failed')==0 and
                    report.get('count')==len(ids),'Corrupt native partition')
            archive=sub/(group+'.jsonl.gz')
            require(archive.is_file() and archive.stat().st_size==gc['archive_bytes'] and
                    hashfile(archive)==gc['archive_sha'],'Changed native archive')
            heads=gc['heads']; record_hashes=gc['record_hashes']
            require(len(heads)==len(record_hashes)==len(ids),'Incomplete native rows')
            hashes={}
            for row_hash in record_hashes:
                require(isinstance(row_hash,(list,tuple)) and len(row_hash)==3,
                        'Invalid native digest record')
                key=(int(row_hash[0]),str(row_hash[1]))
                require(key not in hashes and isinstance(row_hash[2],str) and
                        len(row_hash[2])==64,'Duplicate native digest')
                hashes[key]=row_hash[2]
            require(len(hashes)==len(ids) and summary(heads,b,encoded=hashes)==report,
                    'Changed native archive summary')
        stock_out=cache['stock']; liquid_out=cache['liquid']; vs=cache['vs']
        ph=cache['ph']; checks=cache['checks']
        require(stock_out.shape==self.shared.stock.shape and liquid_out.shape==self.aq.shape and
                vs.shape==(len(stock_out),) and ph.shape==vs.shape and
                checks.shape==(len(stock_out),4),'Changed cached physical shape')
        require(np.isfinite(checks).all() and np.isfinite(ph).all() and
                np.isfinite(vs).all() and (vs>0).all() and
                np.isfinite(stock_out).all() and (stock_out>=0).all() and
                np.isfinite(liquid_out).all() and (liquid_out>=0).all(),
                'Incomplete validated physical batch')
        p.check_head()
        resources=world.dispatch('resources')
        elapsed=perf_counter()-started
        group_stats=cache['group_stats']
        memory_reuse=dict(
            mode='memory',fallback_reason=None,
            groups={g:dict(rows=st['rows'],archive_bytes=st['archive_bytes'],
                           encoded_bytes=st['encoded_bytes'],
                           binding_sha256=st['binding_sha256'],kinds=st['kinds'])
                    for g,st in group_stats.items()},
            rows=sum(st['rows'] for st in group_stats.values()),
            archive_bytes=sum(st['archive_bytes'] for st in group_stats.values()),
            encoded_bytes=sum(st['encoded_bytes'] for st in group_stats.values()),
            decoded_json_once=True,decoded_at='execute_validation',
            rebuilt_sites=False,persisted_summary_verified=True,
            node_snapshot_verified=True,reaction_and_volume_audit=True,
            spatial_ledger_verified=True,cache_integrity_verified=True,
            cold_fallback=False,validation_s=cache.get('validation_s',0.),
            execute_s=cache.get('solve_s',0.),readback_s=elapsed,
            policy=dict(getattr(self,'_memory_policy',None) or {}),
            policy_cold=False,
            cached_state_digest=cache.get('state_key'))
        timing=dict(seconds=elapsed,ranks=resources,memory_reuse=memory_reuse)
        self._memory_cache=None
        self._memory_reuse_last=memory_reuse
        for group,ids in selected_rows.items():
            print('RESTORED',group,len(ids),flush=True)
        return stock_out,liquid_out,vs,ph,checks,timing

    def _validate_group(self,group,gc,cache,folder,sub,p,table,phases,dissolve,
                        selected_rows,stock_out,liquid_out,vs,ph,checks):
        from .activity_world import ActivityAudit
        from .interior_seed import WEIGHTS
        from .gem_washout import signature
        ids=np.asarray(selected_rows[group],dtype=np.int64)
        b=gc['binding']
        require(isinstance(b,dict) and isinstance(b.get('entry'),str) and isinstance(b.get('sha256'),str),
                'Invalid native binding')
        require(b['sha256']==cache['reports'][group].get('system'),'Changed native binding digest')
        entry=Path(b['entry']).resolve()
        require(entry.is_file() and entry.is_relative_to(sub.resolve()),'Changed native binding path')
        binding_system,binding_files=verified(b)
        require(binding_system==b['system'],'Changed native binding content')
        identity_expect=gc['identity_expect']
        require(identity_expect.get('system_sha256')==b['sha256'],'Changed native identity binding')
        report=gc['report']
        require(report==cache['reports'][group] and report.get('failed')==0 and
                report.get('count')==len(ids),'Corrupt native partition')
        archive=sub/(group+'.jsonl.gz')
        require(archive.is_file() and archive.stat().st_size==gc['archive_bytes'] and
                hashfile(archive)==gc['archive_sha'],'Changed native archive')
        heads=gc['heads']; encoded=gc['encoded']
        require(isinstance(encoded,dict) and len(encoded)==len(heads)==len(ids),'Incomplete native rows')
        hashes={}
        for header in heads:
            require(isinstance(header,(list,tuple)) and len(header)==4,'Invalid native header')
            i,d,brief,metrics=header
            key=(i,d)
            require(brief is not None and key in encoded and key not in hashes,
                    'Failed, duplicate or missing native row')
            require(isinstance(encoded[key],(bytes,bytearray)) and len(encoded[key])>0,
                    'Empty native record')
            hashes[key]=digest(encoded[key])
        require(len(hashes)==len(ids) and summary(heads,b,encoded=hashes)==report,
                'Changed native archive summary')
        jobs=gc['jobs']
        require(len(jobs)==len(ids),'Incomplete native domain jobs')
        require([(int(job[0]),str(job[1])) for job in jobs]==
                [(int(i),str(d)) for i,d,_,_ in heads],'Changed native domain order')
        keys=['water_tracer']+[k for k in p.keys[1:] if k in binding_system['components']]
        require(keys[0]=='water_tracer' and len(keys)==len(set(keys)) and
                set(binding_system['components'])==set(keys[1:])|{'Zz'} and
                'Zz' not in keys and len(phases)==len(set(phases)),'Incompatible CT axes')
        cols=[p.keys.index(k) for k in keys]
        labels={r['label']:r['key'] for r in table['species']}
        require(all(k in labels for k in binding_system['phases'][1:]),'Unknown native phase label')
        column=[phases.index(labels[k]) for k in binding_system['phases'][1:]]
        solid_rows={r['key']:r for r in table['species'] if r['state']=='Solid'}
        species_index={name:k for k,name in enumerate(binding_system['species'])}
        ref=cache['selected_reference']
        trace=trace_weights(b,table,files=binding_files,
                            iron=ref.get('aqueous_iron')=='native-xDC',
                            phosphorus=ref.get('aqueous_phosphorus')=='native-xDC')
        route=cache['selected_reference'].get('aqueous_washout',{}).get(group,{})
        passive=route.get('aqueous',{})
        native_positions=[k for k,name in enumerate(keys) if name not in passive]
        active_cols=[cols[k] for k in native_positions]
        for name,info in passive.items():
            require(name in p.keys,'Unknown conserved aqueous component')
            col=p.keys.index(name)
            require(signature(self.aq[ids,col])==info['sha256'],'Changed aqueous IC inventory')
            liquid_out[ids,col]=self.aq[ids,col]
        with GemNode(b) as node:
            require(node.identity==identity_expect,'Changed native engine or system')
            tmpl=node.dump()
        check=Audit(b,tmpl,table)
        activity=ActivityAudit(b)
        require(set(dissolve)<=set(solid_rows),'Unknown dissolution phase')
        processed=0
        kinds={}
        for j,job,header in zip(ids,jobs,heads,strict=True):
            i,d,brief,metrics=header
            cell=int(i); domain=str(d)
            require(int(job[0])==cell and job[1]==domain,'Changed native domain mapping')
            require(isinstance(brief,dict),'Invalid native brief')
            key=(i,d)
            require(key in hashes and key in encoded,'Missing native record')
            rec=json.loads(encoded[key])
            require(isinstance(rec,dict),'Invalid native record')
            method=rec.get('method'); factor=rec.get('factor')
            require(isinstance(method,str) and isinstance(factor,(int,float)) and
                    not isinstance(factor,bool) and np.isfinite(float(factor)) and
                    float(factor)>0,'Invalid native method or factor')
            factor=float(factor)
            require(brief==native_brief(rec),'Changed native brief')
            nested=method=='nested'
            _,dbr,ident=_validate_native_snapshot(binding_system,identity_expect,cell,domain,rec,
                                                  shifted_identity=nested)
            unit=float(job[2]); fluid=job[3]; stock=job[4]; budget=job[5]
            require(np.isfinite(unit) and unit>0 and isinstance(fluid,dict) and
                    isinstance(stock,dict) and isinstance(budget,dict),'Invalid native contact input')
            ledger=Ledger(budget)
            ledger.validate(unit,stock,solid_rows,dissolve)
            job5=[cell,domain,unit,fluid,stock]
            common=[b['sha256'],b['mode'],fingerprint(table),sorted(dissolve)]
            pre_key=fingerprint([job5,budget,common])
            require(rec.get('contact')==pre_key,'Changed native contact authority')
            if nested:
                cert=rec.get('certificate')
                require(isinstance(cert,dict),'Missing constrained certificate')
                pld=cert.get('payload')
                require(isinstance(pld,dict) and set(pld)=={'key','result','trace'},
                        'Invalid constrained certificate')
                result=pld.get('result')
                require(isinstance(result,dict),'Invalid constrained result')
                require(result.get('snapshot')==rec['node'] and result.get('factor')==factor,
                        'Changed constrained return')
                solver=Contact(b,table,dissolve,job5,budget)
                require(solver.key==pld.get('key'),'Changed nested contact key')
                x=np.asarray(solver.restore(cert),dtype=float)
                require(x.shape==ledger.old.shape and np.isfinite(x).all() and (x>=0).all(),
                        'Invalid constrained stock')
                gap,space,used=ledger.balance(x)
                require((gap>=0).all() and np.isfinite(space).all() and np.isfinite(used).all(),
                        'Constrained volume ledger violated')
                require(result.get('audit')==metrics,'Changed constrained audit')
                stored=np.asarray(result.get('stock'),dtype=float)
                require(stored.shape==x.shape and np.array_equal(stored,x),'Changed constrained stock')
                activity.check(rec)
                kind='nested'
            else:
                require(all(k in solid_rows and solid_rows[k]['label'] in species_index
                            for k in ledger.phases),'Unknown ledger phase')
                x=np.array([dbr['xDC'][species_index[solid_rows[k]['label']]]
                            for k in ledger.phases],dtype=float)*(unit/factor)
                require(np.isfinite(x).all() and (x>=0).all(),'Invalid native stock')
                gap,space,used=ledger.balance(x)
                if method=='pair':
                    require(b.get('mode')=='SIA' and factor==1.0,'Pair factor or mode mismatch')
                    pair=tuple(rec.get('pair',()))
                    pairs=list(combinations(sorted(k for k in dissolve if stock.get(k,0)>0),2))
                    require(pair in pairs,'Unknown initial face')
                    q=check.trial(tmpl,cell,fluid,stock,dissolve)
                    require(check.check(q,dbr,1.0)==metrics,'Changed reaction balance')
                    activity.check(rec)
                    require(ledger.valid(x,np.zeros(2)),'Restored unconstrained DBR exceeds volume')
                    kind='pair'
                elif method=='activity-SIA':
                    require(b.get('mode')=='SIA' and factor==1.0,
                            'Activity retry factor or mode mismatch')
                    q=check.trial(tmpl,cell,fluid,stock,dissolve)
                    require(check.check(q,dbr,1.0)==metrics,'Changed reaction balance')
                    activity.check(rec)
                    require(ledger.valid(x,np.zeros(2)),'Activity solution needs constrained contact')
                    kind='activity-SIA'
                elif method=='interior':
                    require(b.get('mode')=='SIA' and factor==1.0,
                            'Interior request factor or mode mismatch')
                    phase=rec.get('phase'); weight=rec.get('weight')
                    require(phase in dissolve and stock.get(phase,0)>0 and weight in WEIGHTS,
                            'Changed interior contact')
                    q=check.trial(tmpl,cell,fluid,stock,dissolve)
                    require(check.check(q,dbr,1.0)==metrics,'Changed reaction balance')
                    activity.check(rec)
                    require(ledger.valid(x,np.zeros(2)),'Interior result requires constrained solve')
                    kind='interior'
                else:
                    rank_key=fingerprint([cell,domain,unit,fluid,stock,sorted(dissolve)])
                    require(rec.get('key')==rank_key,'Changed native input key')
                    attempts=_allowed_regular_attempts(b,check,dissolve,fluid,stock,rec)
                    require((method,factor) in attempts,'Cold input mismatch')
                    scaled_fluid={k:v*factor for k,v in fluid.items()}
                    scaled_stock={k:v*factor for k,v in stock.items()}
                    q=check.trial(tmpl,cell,scaled_fluid,scaled_stock,dissolve)
                    require(check.check(q,dbr,factor)==metrics,'Changed reaction balance')
                    activity.check(rec)
                    require(ledger.valid(x,np.zeros(2)),'Restored unconstrained DBR exceeds volume')
                    kind='regular'
                require((gap>=0).all(),'Negative volume gap')
            unit_phys=unit/factor
            solid=np.zeros(len(phases))
            solid[column]=np.asarray(dbr['xPH'][1:],dtype=float)*unit_phys
            solute=dict(zip(binding_system['components'],dbr['bPS'],strict=True))
            if trace:
                project_traces(solute,dbr['xDC'],trace)
            require(abs(solute.pop('Zz')/factor)<1.e-12,'Non-neutral transport return')
            water=np.array([dbr['xPA'][0],*(solute[k] for k in keys[1:])],
                           dtype=float)*unit_phys
            volume=dbr['vPS'][0]*unit_phys
            require(np.isfinite(volume) and volume>0 and (water>=0).all() and
                    np.isfinite(water).all() and (solid>=0).all() and
                    np.isfinite(solid).all(),'Invalid physical quantity')
            require(all(ident.get(k)==binding_system.get(k) for k in
                        ('species','components','phases')) and
                    (ident.get('system_sha256')==b['sha256'] or nested),
                    'Unverified chemical identity')
            solid_at=np.array([solid[phases.index(k)] for k in ledger.phases],dtype=float)
            require(np.allclose(x,solid_at,rtol=1.e-12,atol=0),'Changed material stock balance')
            stock_out[j]=solid
            if passive:
                liquid_out[j,active_cols]=water[native_positions]
            else:
                liquid_out[j,cols]=water
            vs[j]=volume
            ph[j]=float(dbr['pH'])
            checks[j]=metrics
            kinds[kind]=kinds.get(kind,0)+1
            processed+=1
        require(processed==len(ids),'Incomplete native group readback')
        return dict(rows=processed,archive_bytes=gc['archive_bytes'],
                    encoded_bytes=sum(len(v) for v in encoded.values()),
                    binding_sha256=b['sha256'],kinds=dict(kinds),
                    record_hashes=[[int(i),str(d),hashes[(i,d)]]
                                   for i,d,_,_ in heads])

    def _validate_cache(self,cache,folder):
        started=perf_counter()
        folder=Path(folder)
        p=self.parent
        table=p.table; phases=p.phases; dissolve=p.dissolve
        sub=folder/'native'
        selected_rows=cache['selected_rows']
        require(set(selected_rows)==set(cache['groups'])==set(cache['reports']),
                'Incomplete native response cache')
        n=len(self.shared.stock)
        stock_out=np.zeros_like(self.shared.stock)
        liquid_out=np.zeros_like(self.aq)
        vs=np.full(n,np.nan)
        ph=np.full(n,np.nan)
        checks=np.full((n,4),np.nan)
        seen=np.zeros(n,dtype=np.int64)
        group_stats={}
        for group in selected_rows:
            ids=np.asarray(selected_rows[group],dtype=np.int64)
            require(ids.ndim==1 and ids.size>0 and (ids>=0).all() and (ids<n).all(),
                    'Invalid native row partition')
            require(not seen[ids].any(),'Duplicate native row partition')
            seen[ids]+=1
            gc=cache['groups'][group]
            group_started=perf_counter()
            stats=self._validate_group(group,gc,cache,folder,sub,p,table,phases,
                                       dissolve,selected_rows,stock_out,liquid_out,
                                       vs,ph,checks)
            validation_s=perf_counter()-group_started
            gc.update(stats)
            gc['validation']=dict(rows=stats['rows'],kinds=dict(stats['kinds']),
                                  binding_sha256=stats['binding_sha256'],
                                  archive_bytes=stats['archive_bytes'],
                                  encoded_bytes=stats['encoded_bytes'],
                                  validation_s=validation_s)
            gc['encoded']=None
            gc['jobs']=None
            gc['ids']=None
            group_stats[group]=dict(rows=stats['rows'],
                                    archive_bytes=stats['archive_bytes'],
                                    encoded_bytes=stats['encoded_bytes'],
                                    binding_sha256=stats['binding_sha256'],
                                    kinds=dict(stats['kinds']),
                                    validation_s=validation_s)
        require((seen==1).all(),'Incomplete native row cover')
        require(np.isfinite(checks).all() and np.isfinite(ph).all() and
                np.isfinite(vs).all() and (vs>0).all() and
                np.isfinite(stock_out).all() and (stock_out>=0).all() and
                np.isfinite(liquid_out).all() and (liquid_out>=0).all(),
                'Incomplete validated native batch')
        cache['stock']=stock_out
        cache['liquid']=liquid_out
        cache['vs']=vs
        cache['ph']=ph
        cache['checks']=checks
        cache['group_stats']=group_stats
        cache['validation_s']=perf_counter()-started
        cache['integrity']=_cache_integrity(cache)
        return cache

    def binding(self,group,folder,copy):
        binding=self._package(group,folder,copy)
        if controls.bounded(self.parent.model):
            return dict(binding,numerics=controls.BOUNDED)
        if self.reference.get('chemical_s')==0 and self.reference.get('parent') is None:
            return dict(binding,initial_equilibrium=True)
        return binding

    def _package(self,group,folder,copy):
        base = super().binding(group,folder,copy)
        path = folder/(group+'-trace')
        # Older archives always replay with the IPM they actually used.
        if not copy and not path.exists():
            return base
        p = self.parent
        lower=self.reference.get('aqueous_washout',{}).get(group,{}).get('lower_floor')
        if lower:
            return trace_binding(base,path,copy,p.p['systems'][group]['identity'])
        ids = self.rows[group]
        _,files = verified(base)
        limit = json.loads(files['ipm'])[0]['ipm']['pa_DB']
        trace=['Al','Fe'] if 'aqueous_iron' in self.reference else ['Al']
        if 'aqueous_phosphorus' in self.reference:
            trace.append('P')
        for key in trace:
            if key not in base['system']['components']:
                continue
            amount = self.aq[ids,p.keys.index(key)]/self.dose[ids]
            carriers = {r['key']:r['atoms'][key] for r in p.table['species']
                        if r['state']=='Solid' and r['atoms'].get(key)}
            for j,k in enumerate(self.phases):
                if k not in carriers:
                    continue
                if key=='P':
                    # A surviving trace of solid may itself be below pa_DB.
                    amount += self.shared.stock[ids,j]/self.dose[ids]*carriers[k]
                else:
                    amount = np.where(self.shared.stock[ids,j]>0,np.inf,amount)
            if ((amount>0)&(amount<limit)).any():
                return trace_binding(base,path,copy,p.p['systems'][group]['identity'])
        require(not path.exists(),'Unnecessary trace package')
        return base


def _array_digest(array):
    a=np.ascontiguousarray(array)
    h=hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _memory_state_digest(native):
    p=native.parent
    h=hashlib.sha256()
    def add(label,value):
        h.update(label.encode('utf-8'))
        h.update(b'\0')
        h.update(str(value).encode('utf-8'))
        h.update(b'\0')
    add('reference',fingerprint(native.reference))
    add('sources',fingerprint(dict(native.sources)))
    add('keys',fingerprint(list(p.keys)))
    add('phases',fingerprint(list(p.phases)))
    add('dissolve',fingerprint(list(p.dissolve)))
    add('table',fingerprint(p.table))
    add('model',fingerprint(p.model))
    add('waters',fingerprint(p.p.get('waters')))
    add('systems',fingerprint({g:spec['binding']['sha256']
                               for g,spec in p.p.get('systems',{}).items()}))
    add('permissions',fingerprint(p.p.get('permissions')))
    add('rows',fingerprint({g:[int(v) for v in ids] for g,ids in native.rows.items()}))
    add('shapes',repr((native.aq.shape,native.dose.shape,native.shared.stock.shape)))
    add('aq',_array_digest(native.aq))
    add('dose',_array_digest(native.dose))
    add('shared_stock',_array_digest(native.shared.stock))
    for label in ('available','available_m3','precipitate','precipitate_m3','dissolution',
                  'molar_volume','volume','capacity'):
        if hasattr(native.shared,label):
            value=getattr(native.shared,label)
            if isinstance(value,np.ndarray):
                add('shared_'+label,_array_digest(value))
            else:
                add('shared_'+label,repr(value))
    if hasattr(p,'old'):
        for label in ('pore_m3','solid_mol','aq','dose'):
            if label in p.old:
                value=p.old[label]
                add('old_'+label,_array_digest(value) if isinstance(value,np.ndarray)
                    else fingerprint(value))
    if hasattr(p,'material'):
        add('material_stock',_array_digest(p.material.stock))
        add('material_vm',_array_digest(p.material.vm))
    add('end',repr(p.end))
    add('parent',repr(p.parent))
    add('bath',str(native.bath))
    add('site',repr(p.site))
    return h.hexdigest()


def _plain(value):
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,(list,tuple)):
        return [_plain(v) for v in value]
    if isinstance(value,dict):
        return {str(k):_plain(v) for k,v in value.items()}
    return value


def _cache_integrity(cache):
    h=hashlib.sha256()
    def add(label,value):
        h.update(label.encode('utf-8'))
        h.update(b'\0')
        h.update(fingerprint(_plain(value)).encode('utf-8'))
        h.update(b'\0')
    for label in ('folder','state_key','selected_reference','selected_sources','meta'):
        add(label,cache[label])
    add('selected_rows',{g:[int(v) for v in ids]
                         for g,ids in cache['selected_rows'].items()})
    add('reports',cache['reports'])
    add('group_stats',cache['group_stats'])
    for label in ('stock','liquid','vs','ph','checks'):
        h.update(label.encode('utf-8'))
        h.update(b'\0')
        h.update(_array_digest(cache[label]).encode('utf-8'))
        h.update(b'\0')
    for group in sorted(cache['groups']):
        gc=cache['groups'][group]
        add('group_'+group,dict(binding=gc['binding'],identity_expect=gc['identity_expect'],
                                heads=gc['heads'],record_hashes=gc['record_hashes'],
                                report=gc['report'],archive_sha=gc['archive_sha'],
                                archive_bytes=gc['archive_bytes'],validation=gc['validation'],
                                rows=gc['rows'],kinds=gc['kinds'],
                                binding_sha256=gc['binding_sha256'],
                                encoded_bytes=gc['encoded_bytes']))
    return h.hexdigest()


def _validate_native_snapshot(binding_system,identity_expect,cell,domain,record,
                              *,shifted_identity=False):
    node=record.get('node')
    require(isinstance(node,dict) and isinstance(node.get('payload'),dict),
            'Missing native node')
    payload=node['payload']
    require(payload.get('schema')=='frreact.gem-node/1','Wrong native snapshot schema')
    require(domain_key(payload.get('cell'),payload.get('domain'))==(cell,domain),
            'Native snapshot domain mismatch')
    identity=payload.get('identity')
    require(isinstance(identity,dict),'Missing native identity')
    # A fresh DBR can use the selected native stop or the registered
    # refinement. Keep all engine, axis, binding and mode checks below.
    from .gem_node import ipm_controls
    active=ipm_controls(binding_system,True)
    if all(identity.get(k)==v for k,v in active.items()):
        identity_expect=identity_expect | active
    require(all(identity.get(k)==binding_system.get(k) for k in
                ('species','components','phases')),'Unverified native chemical identity')
    if shifted_identity:
        # Contact.shifted registers its cell-local auxiliary-potential package
        # with the default AIA mode; only system_sha256 and (SIA->AIA) mode
        # differ after selecting the validated stopping profile.
        require({k:v for k,v in identity.items() if k not in ('system_sha256','mode')}==
                {k:v for k,v in identity_expect.items() if k not in ('system_sha256','mode')},
                'Changed native engine identity')
        require(identity.get('mode') in ('AIA',identity_expect.get('mode')),
                'Changed native solve mode')
        require(isinstance(identity.get('system_sha256'),str) and
                len(identity['system_sha256'])==64,'Invalid native system digest')
        if identity.get('mode')==identity_expect.get('mode'):
            require(identity.get('system_sha256')==identity_expect.get('system_sha256'),
                    'Changed native system identity')
    else:
        require(identity==identity_expect,'Changed native identity')
    require(node.get('sha256')==fingerprint(payload),'Changed native snapshot digest')
    dbr=payload.get('dbr')
    require(isinstance(dbr,dict),'Missing native DBR')
    check_node(binding_system,dbr)
    return payload,dbr,identity


def _allowed_regular_attempts(binding,check,dissolve,fluid,stock,record):
    mode=binding.get('mode')
    factors=(1.,3.,10.,5.,7.,11.,13.,17.,19.)
    attempts=[('AIA',f) for f in factors]
    if mode=='SIA' and 'Ferrosilite' in stock and 'Ferrosilite' in dissolve:
        if fluid.get('Fe',0.)==0.:
            attempts += [('Fe-seed',f) for f in factors]
        else:
            attempts=[('AIA',1.),('AIA',3.),('AIA',.7),('AIA',.1),
                      ('Fs-start',1.),('Fs-half',1.),('Fs-near',1.),('Fs-zero',1.)]
            attempts += [('AIA',f) for f in factors[2:]]
            for method in ('Fs-half','Fs-near','Fs-zero','pyroxene-zero','Di-zero'):
                attempts += [(method,f) for f in (1.,3.,10.,.7,.1)
                             if (method,f) not in attempts]
    if mode=='SIA' and not dissolve:
        from .gem_ct_batch import initial_stock_candidate, INITIAL_STOCK, _initial_history
        if (record.get('method')==INITIAL_STOCK and initial_stock_candidate(binding,check,fluid,stock)
                and _initial_history(record.get('attempts'))):
            attempts.append((INITIAL_STOCK,1.))
        attempts.extend(('AIA',f) for f in (.7,.1,.5,2.,.3,.01,1.5,4.,8.,.2))
        reseed=[('reseed',f) for _,f in attempts]
        attempts += reseed
        method=record.get('method'); factor=record.get('factor')
        from . import gem_trace_retry as trace
        if method==trace.METHOD:
            require(check.redox,'Trace retry requires finite redox')
            trace.validate(binding,record)
            attempts.append((method,1.))
        if isinstance(method,str) and method.startswith('face:'):
            parts=method.split(':')
            if len(parts)==3 and parts[1] in check.solids and factor in (1.,3.,10.,.1):
                attempts.append((method,factor))
        if stock.get('Albite',0.)>0:
            attempts.insert(1,('Albite-bracket',1.))
        if (stock.get('Muscovite',0.)>0 and stock.get('Annite',0.)>0 and
                stock.get('Ferrosilite')==0.):
            attempts.insert(1,('Ferrosilite-bracket',1.))
    if record.get("method") == "stock-seed":
        from .gem_ct_batch import valid_stock_retry_history
        if valid_stock_retry_history(mode, dissolve, stock, record.get("attempts")):
            attempts.append(("stock-seed", 1.))
    return attempts


def _failed_first(errors):
    """Retain only domain keys, never a previous decision or chemical state."""
    return frozenset(sorted((i,d) for i,d,_,history in errors
                            if history and isinstance(history[0],(list,tuple))
                            and len(history[0])==3 and history[0][0]=='AIA'
                            and 'E07IPM:' in str(history[0][-1]))[:8])


def _native_group(world,options,jobs,priority):
    """Solve a small subset first. All successful batches retain the original order."""
    from .petsc_coupling import dispatch_gem_jobs
    def solve(part):
        raw=dispatch_gem_jobs(world,'gem_native_rows',options,part)
        rows,encoded=unpack_native(raw)
        require([(i,d) for i,d,_,_ in rows]==[job[:2] for job in part],'Domain order error')
        return rows,encoded
    first=[job for job in jobs if job[:2] in priority] if priority else []
    if not first or len(first)==len(jobs):
        rows,encoded=solve(jobs)
        return rows,encoded,False
    rows,encoded=solve(first)
    # A mixed batch can change the retry policy. Only a repeated direct
    # singularity fixes the rejection class independently of all unseen rows.
    failed=[r for r in rows if r[2] is None]
    if failed and isinstance(options[0],dict) and options[0].get('initial_equilibrium'):
        # At A0 there is no shorter step. Preserve the complete diagnostic of
        # an independently failed contact before dispatching the rest of the grid.
        from .gem_ct_batch import _same_bulk_divergence
        # A failed finite-water candidate can append its own diagnostic.
        if any(_same_bulk_divergence(r[3][:6]) for r in failed):
            return rows,encoded,True
    if failed and type(contact_failure(failed)) is GrowthRejection and _failed_first(failed):
        return rows,encoded,True
    rest,other=solve([job for job in jobs if job[:2] not in priority])
    require(encoded.keys().isdisjoint(other),'Duplicate native contact')
    rows.extend(rest)
    rows.sort(key=lambda r:r[0])
    require([(i,d) for i,d,_,_ in rows]==[job[:2] for job in jobs],'Domain order error')
    encoded.update(other)
    return rows,encoded,False


def _solve_native(contact,owner,world,folder):
    started=perf_counter()
    folder=Path(folder)
    folder.mkdir()
    sub=folder/'native'
    sub.mkdir()
    put(sub/'parent.json',contact.reference)
    reports={}; errors=[]; cache_groups={}
    total_rows=sum(len(contact.rows[g]) for g in contact.rows)
    policy=memory_reuse_policy(total_rows)
    owner._memory_policy=policy
    priority=getattr(owner.parent,'_failed_domains',())
    completed=0
    partial=None
    groups=list(contact.rows)
    if (contact.reference.get('chemical_s')==0 and contact.reference.get('parent') is None
            and not contact.dissolve and 'Ilmenite' in contact.phases and 'H' in contact.parent.keys):
        # The most rock-rich initial contact can exhaust the aqueous phase.
        # Dispatch it first. Successful inputs remain in physical row order.
        stock=contact.shared.stock
        hydrogen=contact.aq[:,contact.parent.keys.index('H')]
        eligible=(stock[:,contact.phases.index('Ilmenite')]>0)&(hydrogen>0)
        ratio=np.divide(stock.sum(axis=1),hydrogen,out=np.zeros(len(stock)),where=eligible)
        cell=int(np.argmax(ratio))
        if ratio[cell]>1. and cell<contact.parent.layout.n_mobile:
            group=next(g for g in groups if cell in contact.rows[g])
            groups.remove(group)
            groups.insert(0,group)
            priority={(cell,'mobile')}
    for group in groups:
        b=contact.binding(group,sub,True)
        spec=contact.parent.p['systems'][group]
        identity_expect=dict(spec['identity'],system_sha256=b['sha256'])
        jobs=list(contact.jobs(group))
        # Send a transient hint scope only. Keep serialised bindings, audit keys
        # and old checkpoints independent of this optimisation.
        scoped = dict(b, warm_scope=fingerprint([contact.reference, group, identity_expect]))
        options=(scoped,contact.parent.table,contact.dissolve,False)
        rows,encoded,stopped=_native_group(world,options,jobs,priority)
        completed+=len(rows)
        errors.extend(r for r in rows if r[2] is None)
        if errors and contact.parent.model['scope']=='CT_PRODUCTION':
            failed={(i,d) for i,d,rec,_ in rows if rec is None}
            put(sub/(group+'-contacts.json'),[job for job in jobs if job[:2] in failed])
        if stopped:
            partial=dict(group=group,planned=total_rows,completed=completed,
                         skipped=total_rows-completed,first=[(i,d) for i,d,_,_ in rows])
            break
        path=sub/(group+'.jsonl.gz')
        with gzip.open(path,'xb',compresslevel=2) as stream:
            reports[group]=write_native(stream,rows,b,encoded=encoded)
        print('SOLVE',group,reports[group],flush=True)
        if policy['enabled']:
            cache_groups[group]=dict(
                binding=b,identity_expect=identity_expect,jobs=jobs,heads=rows,
                encoded=encoded,report=reports[group],archive_sha=hashfile(path),
                archive_bytes=path.stat().st_size,
                ids=np.array(contact.rows[group],dtype=np.int64).copy())
    put(sub/'solve.json',dict(seconds=perf_counter()-started,
                              ranks=world.dispatch('resources')))
    contact.parent.check_head()
    if errors:
        put(sub/'rejected.json',errors)
        error=contact_failure(errors)
        error.failed_domains=_failed_first(errors)
        error.partial_batch=partial
        raise error
    require(completed==total_rows and partial is None,'Incomplete chemical batch')
    put(sub/'chemical.json',reports)
    reports_loaded=load(sub/'chemical.json')
    meta=dict(controls=contact.reference,sources=dict(contact.sources),
              native=hashfile(sub/'chemical.json'),reports=reports_loaded)
    if contact.reference.get('scope')=='CT_PRODUCTION':
        meta['row_encoding']='canonical-jsonl-v1'
    put(folder/'chemical.json',meta)
    meta_loaded=load(folder/'chemical.json')
    for group,gc in cache_groups.items():
        gc['report']=reports_loaded[group]
    if policy['enabled']:
        cache=dict(
            folder=str(folder.resolve()),state_key=_memory_state_digest(owner),
            selected_reference=meta_loaded['controls'],
            selected_sources=meta_loaded['sources'],
            selected_rows={g:np.array(contact.rows[g],dtype=np.int64).copy()
                           for g in contact.rows},
            groups=cache_groups,reports=reports_loaded,meta=meta_loaded,
            encoded_bytes=sum(len(v) for gc in cache_groups.values()
                              for v in gc['encoded'].values()),
            archive_bytes=sum(gc['archive_bytes'] for gc in cache_groups.values()),
            rows=sum(len(gc['heads']) for gc in cache_groups.values()),
            solve_s=perf_counter()-started)
        contact._validate_cache(cache,folder)
        owner._memory_cache=cache
    else:
        owner._memory_cache=None


def trace_binding(base,path,copy,identity):
    """Archive a numerical IPM variant for positive traces below the IC input floor.

    Preserve the signed request and its entire native package alongside this
    variant. No changes to DCH, DBR, activities, mass or convergence criteria.
    """
    _,files = verified(base)
    data = json.loads(files['ipm'])
    ipm = data[0]['ipm']
    require(0 < ipm['pa_DcMin'] < ipm['pa_DB'],'Unsupported trace controls')
    ipm['pa_DB'] = ipm['pa_DcMin']
    files['ipm'] = json.dumps(data,sort_keys=True,allow_nan=False).encode()
    entry = path/'salts.lst'
    if copy:
        path.mkdir()
        entry.write_bytes(Path(base['entry']).read_bytes())
        for role,blob in files.items():
            (path/('salts-'+role+'.json')).write_bytes(blob)
    variant = register(entry,base['source'],mode=base['mode'])
    require(verified(variant)[1]==files and
            variant['system']['listing_sha256']==base['system']['listing_sha256'],
            'Changed trace package')
    with GemNode(variant) as node:
        require(node.identity==dict(identity,system_sha256=variant['sha256']),
                'Changed native trace axes or controls')
    return dict(variant,trace_parent=base['sha256'])


def verify_interval_clock(plan,interval):
    from .gem_amr import VERSION as AMR
    fixed=plan.get('coupling_clock')
    passage=plan.get('mineral_kinetics',{}).get('passage')
    if 'time_plan' in interval:
        from transport_runtime.contract import LIMITS
        from .gem_coupling_clock import limits
        step_clock.verify(interval,limits(LIMITS,passage))
    if passage or plan.get('mineral_kinetics',{}).get('integrator')==AMR:
        from .gem_coupling_clock import check_interval
        require(fixed is None,'Cannot combine advective control with a fixed interval')
        check_interval(passage,interval,interval.get('inlet_flow_m3_s',
                       plan['initial']['boundary']['inlet_flow_m3_s']))
    if fixed is None:
        return
    require(all(type(interval.get(k)) in (int,float) for k in ('start_s','end_s','duration_s'))
            and isinstance(interval.get('transport'),dict),'Missing fixed interval data')
    if interval['end_s']==0:
        require(interval['start_s']==interval['duration_s']==0 and not interval['transport'],
                'Unexpected transport during initial equilibrium')
        return
    period=fixed['interval_s']
    diag=interval['transport'].get('diagnostics')
    require(isinstance(diag,dict) and type(diag.get('substeps')) is int
            and diag['substeps']==fixed['transport_substeps'],'Wrong transport solver substep count')
    require(interval['end_s']-interval['start_s']==interval['duration_s']==period
            and interval['start_s']>=0 and interval['start_s']%period==0
            and type(interval['transport'].get('steps')) is int
            and interval['transport']['steps']==fixed['transport_substeps'],
            'Wrong fixed coupling or transport interval')


def cold(world,grid,cp):
    """Each retained generation has its own contact inputs, even after rotation."""
    require(cp.manifest['metadata']['model']==grid.model,'Wrong checkpoint model or engine')
    cp.verify()
    interval = load(cp.directory/'interval.json')
    verify_interval_clock(grid.p,interval)
    require(interval.get('point')==grid.point and
            interval['solution']==grid.p['waters'][interval['bath']]['system'],'Wrong checkpoint T/P or liquid')
    require(interval['end_s']==cp.manifest['clock_s'] and interval['parent']==cp.manifest['parent'],
            'Unbound interval')
    renewal=None
    with np.load(cp.directory/'contact.npz') as data:
        if 'renewal' in interval:
            require(grid.model.get('chemistry_engine')=='PhreeqcRM','Invalid renewal engine')
            grid.prepare(world)
            old={k:data[k] for k in ('solid_mol','throat_mol','storage_mol')}
            resident=data['aq']
        else:
            contact = grid.contact(dict(solid_mol=data['solid_mol']),data['aq'],interval)
    with TemporaryDirectory(dir=cp.directory.parent) as tmp:
        folder = Path(tmp)
        for name,rel in cp.manifest['metadata']['reaction'].items():
            path = folder/rel
            require(path.resolve().is_relative_to(folder),'Invalid reaction path')
            path.parent.mkdir(exist_ok=True,parents=True)
            os.link(cp.directory/name,path)
        if 'renewal' in interval:
            from .rm_cycle_contact import integrate
            state,renewal=integrate(world,grid,old,interval,folder)
            solid,liquid,vs,ph,checks,_=state
            require(np.array_equal(grid.aq,resident),'Changed renewal resident input')
        else:
            solid,liquid,vs,ph,checks,_ = contact.readback(world,folder)
    from .gem_ct_feedback import apply_domains
    # Archived generations used the post-merge subtraction during allocation.
    feedback=load(cp.directory/'feedback.json')
    basis=feedback.get('solid_extent_basis')
    if 'passage' in grid.p.get('mineral_kinetics',{}) or 'amr_native_calls' in feedback:
        from .gem_coupling_clock import check_feedback
        check_feedback(interval,feedback)
    require(basis in (None,'direct-v1'),'Unknown solid extent basis')
    delta=grid.reaction_delta if basis else None
    if basis:
        require(delta is not None,'Missing direct solid extent')
    if renewal is None:
        after,_ = apply_domains(grid.material,grid.layout,grid.target,solid,delta=delta,
                                dry=getattr(grid,'dry_films',None))
    else:
        after=renewal.updated
        require(feedback.get('renewal')==renewal.audit['renewal'],'Changed renewal evidence')
    with np.load(cp.directory/'trial.npz') as data:
        if 'throat_phases' in data:
            from .ct_throats import check_inventory
            grid.prepare(world)
            pl=grid.placement
            require(data['throat_phases'].tolist()==[grid.phases[i] for i in pl.phases]
                    and data['throat_mol'].shape[1]==len(pl.phases),'Changed throat phase mapping')
            check_inventory(data['throat_mol'],pl.capacity_m3,pl.molar_volume_m3,
                            (after.stock-after.fixed_stock)[:,pl.target,pl.phases],after.pore()[:,pl.target])
        if renewal is not None:
            require(np.array_equal(renewal.filled,data['throat_mol']),'Changed renewal throat stock')
        if 'film_transition' in feedback or 'reaction_film_cells' in data:
            from .common_feedback import film_change
            stored=grid.split(after,resolved=cp.manifest['metadata'].get('storage_support')==FILM_CLOSURE)
            require(feedback.get('film_transition')==film_change(grid.layout,stored)
                    and 'reaction_film_cells' in data
                    and np.array_equal(data['reaction_film_cells'],grid.layout.cells)
                    and np.array_equal(data['film_cells'],stored.cells)
                    and np.array_equal(data['volume_m3'],stored.volume_m3)
                    and np.array_equal(data['exchange_m3_s'],stored.exchange_m3_s)
                    and len(data['storage_mol'])==len(stored.volume_m3),
                    'Changed film transition')
        require(('reaction_delta_mol' in data)==bool(basis) and
                (not basis or np.array_equal(data['reaction_delta_mol'],delta)),
                'Cold recovery mismatch reaction extent')
        if 'mineral_kinetics' in grid.p:
            require(feedback.get('mineral_kinetics') ==
                    grid.p['mineral_kinetics'], 'Changed mineral kinetics scenario')
        if 'mineral_access' in grid.p:
            require(feedback.get('mineral_access') ==
                    gem_access.exposure(grid.p, interval['duration_s']),
                    'Changed mineral access scenario')
        if not grid.end and gem_design.aqueous_initialization(grid.p):
            report = load(cp.directory/'feedback.json')
            require(report.get('initialization') == gem_design.AQUEOUS_INITIALIZATION
                    and report['mineral_contacts'] == 0 and not any(report['bath_in_mol'])
                    and not any(report['bath_out_mol']) and report['free_water_change_kg'] == 0.
                    and np.array_equal(data['solid_mol'], grid.reference.stock)
                    and np.array_equal(data['storage_mol'], grid.aq)
                    and np.array_equal(data['trial_mol'], grid.aq)
                    and np.array_equal(data['volume_m3'], grid.layout.volume_m3)
                    and not data['throat_mol'].any()
                    and (data['pressure_Pa'] == grid.table['P_Pa']).all(),
                    'Changed zero-time storage or mineral inventory')
        for name,value in dict(phase=grid.phases,components=grid.keys,aqueous_mol=liquid,
                solid_mol=after.stock,pore_m3=after.pore(),solution_m3=vs,native_pH=ph,native_residuals=checks).items():
            require(np.array_equal(value,data[name]),'Cold recovery mismatch '+name)


def verify_endpoint(world,grid,path,cp):
    """Reopen the archived copy with the current communicator, without advancing time."""
    manifest = load(path/'manifest.json')
    digest = hashfile(path/'manifest.json')
    require(manifest == cp.manifest and digest == hashfile(cp.directory/'manifest.json'),
            'Endpoint differs from committed generation')
    grid.check_head()
    cold(world,grid,Checkpoint(path,manifest))
    grid.check_head()
    require(hashfile(path/'manifest.json')==digest,'Endpoint changed during native readback')
    receipt = dict(schema='frreact.gem-endpoint-readback/1',request=grid.model['request'],
                   checkpoint=manifest['id'],clock_s=manifest['clock_s'],manifest_sha256=digest,
                   ranks=world.size,contacts=sum(len(ids) for ids in grid.groups.values()),
                   fields=['phase','components','aqueous_mol','solid_mol','pore_m3','solution_m3',
                           'native_pH','native_residuals'])
    if not grid.end and gem_design.aqueous_initialization(grid.p):
        receipt.update(initialization=gem_design.AQUEOUS_INITIALIZATION, mineral_contacts=0,
                       aqueous_domains=len(grid.aq))
        receipt['fields'].extend(['storage_mol','trial_mol','volume_m3','throat_mol','pressure_Pa'])
    directory = path.parent.parent/'readbacks'
    directory.mkdir(exist_ok=True)
    target = directory/(manifest['id']+'.json')
    if target.exists():
        require(load(target)==receipt,'Conflicting native readback receipt')
    else:
        with TemporaryDirectory(dir=directory) as tmp:
            source = Path(tmp)/target.name
            put(source,receipt)
            os.link(source,target)
    print('ENDPOINT_READBACK',path.name,receipt,flush=True)


def commit(store,grid,d,interval):
    paths = {p.name:p for p in (d/'state').iterdir()}
    paths.update({k:d/k for k in ('interval.json','contact.npz')})
    reaction = {}
    for p in (d/'reaction').rglob('*'):
        if p.is_file():
            rel = str(p.relative_to(d/'reaction'))
            name = 'native-'+rel.replace('/','-')
            require(name not in paths,'Duplicate native artifact')
            reaction[name] = rel
            paths[name] = p
    metadata = dict(model=grid.model,reaction=reaction,bath=interval['bath'])
    grid.check_head()
    if grid.model.get('chemistry_engine')=='PhreeqcRM':
        # The lossless trial archive already contains the full physical rows.
        # Reference its hashed arrays from the global cell index.
        metadata['cell_storage']='ct-trial-arrays/1'
        metadata['storage_support']=interval['storage_support']
        return store.commit(shape=grid.model['shape_zyx'],clock_s=interval['end_s'],parent=interval['parent'],
            metadata=metadata,cells=({'cell':i} for i in range(grid.layout.n_mobile)),
            artifacts={k:(p,hashfile(p)) for k,p in paths.items()})
    with np.load(paths['trial.npz']) as data:
        return store.commit(shape=grid.model['shape_zyx'], clock_s=interval['end_s'],parent=interval['parent'],
            metadata=metadata,cells=physical_rows(dict(data)),artifacts={k:(p,hashfile(p)) for k,p in paths.items()})


def check_step_space(root):
    """Allow for scratch, commit and a rejected trial, with 1 GiB left over."""
    import errno
    size=128*1024**2
    head=root/'checkpoints/HEAD.json'
    if head.exists():
        for row in load(head):
            directory=head.parent/row['id']
            size=max(size,sum(f.stat().st_size for f in directory.rglob('*') if f.is_file()))
    free=shutil.disk_usage(root).free
    minimum=1024**3+3*size
    if free<minimum:
        raise OSError(errno.ENOSPC,
            f'No space left on device for another CT trial: free={free} required={minimum}',str(root))
    return free,minimum


def run(world,root,request,publish,*,stop_clock=None,observation=None,probe_s=None,renewal=False,
        step_end_reaction=False):
    from transport_runtime.adaptive import prune
    from transport_runtime.contract import LIMITS
    from . import gem_coupling_clock as coupling
    store = RollingStore(root/'checkpoints')
    from .rm_ht_database import VERSION as RM_HT
    if request.get('schema')==RM_HT:
        from .rm_ht_plan import verify
        plan=verify(request)
    else:
        plan = gem_design.verify(request['plan'])
    finite_rate='wetted' in plan.get('mineral_kinetics',{})
    passage=plan.get('mineral_kinetics',{}).get('passage')
    if finite_rate:
        LIMITS=coupling.limits(LIMITS,passage)
    require(not gem_design.aqueous_initialization(plan) or request['kind']=='history',
            'Unexpected aqueous initialization outside history')
    bounded=controls.bounded(plan['model'])
    controls.local_basis(plan)
    world.trace_transport = controls.trace_transport(plan)
    world.darcy_gamg = controls.darcy_controls(plan)
    world.reference_gamg = controls.reference_controls(plan)
    world.static_bath_gamg = controls.static_bath_controls(plan)
    world.static_bath_fsum = controls.static_bath_fsum(plan)
    world.transient_storage_gamg = controls.transient_storage_controls(plan)
    if bounded or getattr(world,'bounded_ct',False):
        result=world.dispatch('gem_ct_numerics',dict(numerics=plan['model'].get('numerics','strict')))
        require(result==[bounded]*world.size,'Inconsistent GEMS CT stopping rules')
    schedule = request['schedule']
    fixed=controls.coupling_clock(plan,request.get('kind'),schedule)
    residence=request.get('schema')==RM_HT and 'residence' in plan['model']
    if residence:
        from .rm_contact import ContactInvariant
        from .rm_throughflow import Residence, RefinementFailure, HALF_YEAR, growth_ceiling
        require(LIMITS['maximum_s']==HALF_YEAR,'Wrong residence time ceiling')
        require(not step_end_reaction and not renewal,'Cannot override frozen residence policy')
        # Reuse only the external growth clock. Preserve the first resolved
        # exchange at a feed/point change, and the original aqueous A0.
        step_end_reaction=True
    if step_end_reaction:
        require(request.get('schema')==RM_HT and request.get('kind')=='history'
                and finite_rate and not fixed and not passage and not renewal and probe_s is None,
                'Incompatible step-end reaction policy')
    if request.get('schema')!=RM_HT:
        gem_conditions.verify_schedule(plan,schedule)
    plan['model']['request'] = root.name
    grids = {}
    def select(point):
        if point not in grids:
            g=Grid(gem_conditions.at_point(plan,point),point)
            if (renewal or residence) and request.get('schema')==RM_HT and finite_rate and not passage:
                g.renewal_enabled=True
            g.head=lambda: load(store.head) if store.head.exists() else []
            grids[point]=g
        return grids[point]
    grid=select(None)
    grid.expected = grid.head()
    cp = None
    if grid.expected:
        cp,failures = store.recover()
        grid=select(gem_conditions.point_at(schedule,cp.manifest['clock_s']))
        grid.expected=grid.head()
        cold(world,grid,cp)
        publish(cp,'RECOVERED',failures=failures)
    elif (root/'ledger.jsonl').exists() and any(json.loads(line)['checkpoint'] is not None
            for line in (root/'ledger.jsonl').read_text().splitlines()):
        raise ValueError('Missing committed HEAD, cannot initialize again')
    failed_domains={}
    while True:
        clock = cp.manifest['clock_s'] if cp else 0
        if cp:
            if request['kind']!='history' or clock==0 or any(clock==s['end_s'] for s in schedule):
                tag = 'A0' if not clock else cp.manifest['metadata']['bath']
                if clock and not any(clock==s['end_s'] for s in schedule):
                    tag = 'day-'+str(clock/86400)
                path = root/'endpoints'/tag
                if not path.exists():
                    path.parent.mkdir(exist_ok=True)
                    with TemporaryDirectory(dir=path.parent) as tmp:
                        saved = Path(tmp)/tag
                        shutil.copytree(cp.directory,saved,copy_function=os.link)
                        saved.rename(path)
                require(hashfile(path/'manifest.json')==hashfile(cp.directory/'manifest.json'),'Endpoint changed')
            accepted_detail={}
            timing_file=cp.directory/'timing.json'
            if timing_file.exists():
                timing=load(timing_file)
                delta=timing.get('resource_close_delta') or {}
                advance_delta=timing.get('resource_advance_delta') or delta
                lifecycle=timing.get('lifecycle') or {}
                phases=lifecycle.get('phases') or {}
                accepted_detail=dict(
                    timing=dict(
                        close_grid_s=timing.get('close_grid_s'),
                        close_grid_work_s=timing.get('close_grid_work_s'),
                        close_phase_s=timing.get('close_phase_timing'),
                        resource_totals=advance_delta.get('totals'),
                        close_grid_resource_totals=delta.get('totals')),
                    lifecycle_phases=phases,
                    native_s=phases.get('native_execute',0.)+phases.get('native_readback',0.),
                    transport_s=phases.get('transport',0.),
                    advance_s=lifecycle.get('advance_to_close_s',0.)+(timing.get('close_grid_s') or 0.))
            publish(cp,'ACCEPTED',**accepted_detail)
            if clock==0 or any(clock==s['end_s'] for s in schedule):
                verify_endpoint(world,grid,path,cp)
            prune(store,grid.model)
            if clock==schedule[-1]['end_s']:
                return
        if (root/'pause-after-commit').exists():
            return
        stage = next(s for s in schedule if clock<s['end_s'])
        step_end=stage['end_s']
        if stop_clock is not None:
            require(request.get('schema')==RM_HT and clock<stop_clock<=schedule[-1]['end_s'],
                    'Invalid PhreeqcRM observation time')
            step_end=min(step_end,stop_clock)
        if observation is not None:
            step_end=observation(clock,step_end,LIMITS['minimum_s'])
        target=select(stage.get('point')) if cp else grid
        target.expected=grid.expected
        adaptive_history=not fixed and request['kind']=='history' and cp is not None and clock!=stage['start_s']
        rejected=hold=None
        resolution_retry=None
        proposal=None
        window=None
        legacy_window=0
        if fixed:
            end=clock+fixed['interval_s'] if cp else 0
            require(end<=stage['end_s'],'Fixed interval crosses stage boundary')
        else:
            dt = LIMITS['initial_s']
            if cp and clock!=stage['start_s']:
                committed=load(cp.directory/'interval.json')
                previous=committed['duration_s']
                if adaptive_history and not finite_rate:
                    hold,legacy_window=growth_state(cp,previous,maximum=LIMITS['maximum_s'])
                dt=min(LIMITS['maximum_s'],previous if hold else 2*previous)
                if finite_rate:
                    parent_report=load(cp.directory/'feedback.json')
                    prior=parent_report['reaction_clock']
                    if not LIMITS['minimum_s']<=prior['next_s']<=LIMITS['maximum_s']:
                        require(committed['end_s']==clock,'Changed CT restart clock')
                        prior=dict(prior,next_s=step_clock.restored_request(
                            prior['next_s'],committed['start_s'],clock,previous,LIMITS))
                    dt=coupling.next_dt(prior,previous,LIMITS)
                    if step_end_reaction:
                        from .rm_cycle import step_end_proposal
                        dt=step_end_proposal(root,cp,stage,prior,LIMITS)
                        if residence:
                            # The first restart may still carry a pre-predictor proposal.
                            control=parent_report.get('renewal',{}).get('control')
                            dt=min(dt,growth_ceiling(control,LIMITS['minimum_s']))
                    elif 'renewal' in parent_report:
                        dt=parent_report['renewal']['window']['interval']
                    elif 'resume_renewal' in prior:
                        dt=prior['resume_renewal']['interval']
                    if (renewal and adaptive_history and not passage and target is grid and
                            request.get('schema')==RM_HT and probe_s is None):
                        from .rm_cycle import propose
                        window=propose(root,cp,stage,step_end,LIMITS)
                        if window is not None:
                            dt=window.seconds
                    if probe_s is not None:
                        require(request.get('schema')==RM_HT and stop_clock is not None
                                and LIMITS['minimum_s']<=probe_s<=LIMITS['maximum_s'],
                                'Invalid isolated step probe')
                        dt,probe_s=probe_s,None
            if cp and passage:
                pore=load(cp.directory/'feedback.json')['pore_after_m3']
                flow=stage.get('inlet_flow_m3_s',target.initial['boundary']['inlet_flow_m3_s'])
                dt=coupling.advective_step(passage,flow,pore,dt)
            elif cp and getattr(target,'renewal_enabled',False) and clock==stage['start_s']:
                from .rm_cycle import passage_time
                pore=load(cp.directory/'feedback.json')['pore_after_m3']
                flow=stage.get('inlet_flow_m3_s',target.initial['boundary']['inlet_flow_m3_s'])
                dt=min(dt,passage_time(pore,flow,LIMITS))
            proposal = step_clock.plan(clock,step_end,dt,LIMITS,strict_min=bool(passage)) if cp else None
            end = proposal.end_s if proposal else 0
            if step_end_reaction:
                target.step_end_requested=dt
        while True:
            check_step_space(root)
            if residence:
                window=(Residence(proposal.duration_s,1) if cp and target is grid
                        and clock>stage['start_s'] else None)
                target.resolution_retry=resolution_retry
            # A fresh solve at the same stage ceiling can fail again in a few
            # contacts. Recovery starts without hints. Never defer a stage end.
            ceiling=(adaptive_history and proposal.at_cap
                     and end<stage['end_s'] and previous<end-clock)
            target._failed_domains=failed_domains.get(stage['start_s'],()) if ceiling else ()
            initial_bath = gem_design.initial_bath_key(grid.model, grid.p['waters'])
            publish(cp,'TRIAL',trial_s=end,bath=stage['bath'] if cp else initial_bath)
            with TemporaryDirectory(dir=root) as tmp:
                d = Path(tmp)
                world.records.clear()
                try:
                    if finite_rate:
                        target.kinetic_retry=rejected is not None
                    options={} if window is None else dict(window=window)
                    if residence and proposal is not None:
                        options['time_plan']=proposal
                    interval = target.advance(world,cp,stage,end,d,prior=grid,**options)
                    verify_interval_clock(plan,interval)
                except (ValueError,RuntimeError) as exc:
                    timing=getattr(target,'last_advance_timing',None)
                    failed = root/('rejected-'+uuid4().hex)
                    failed.mkdir()
                    for path in d.rglob('*.json'):
                        if path.name.endswith('-contacts.json') or path.name in ('interval.json','rejected.json','parent.json','chemical.json'):
                            shutil.copy2(path,failed/(path.parent.name+'-'+path.name))
                    locate_contact_failure(failed,exc)
                    failure=dict(parent=grid.expected,trial_s=end,error=str(exc))
                    if ceiling and hasattr(exc,'failed_domains') and not getattr(exc,'partial_batch',None):
                        failed_domains[stage['start_s']]=exc.failed_domains
                    partial=getattr(exc,'partial_batch',None)
                    if partial:
                        failure['partial_batch']=partial
                        failure['error']+=f" 已算 {partial['completed']} 个接触，其余 {partial['skipped']} 个未执行。"
                    if isinstance(exc, LinearDivergence):
                        try:
                            failure[exc.archive_key]=archive_linear_failure(failed,exc)
                        except OSError as error:
                            failure[exc.archive_key+'_archive_error']=str(error)
                    detail={}
                    if timing is not None:
                        failure['timing']=timing
                        delta=timing.get('resource_delta') or {}
                        detail=dict(failed_phase=timing.get('failed_phase'),
                                    advance_s=timing.get('total_s'),
                                    phases=timing.get('phases'),
                                    resource_totals=delta.get('totals'))
                    resolution_retry=None
                    if residence and isinstance(exc,RefinementFailure):
                        resolution_retry=exc.decision
                        failure['refinement_failure']=detail['refinement_failure']=resolution_retry
                    if window is not None and not residence:
                        diagnostic=getattr(exc,'renewal_failure',None)
                        shorter=window.retry(diagnostic['correction'] if diagnostic else None)
                        if diagnostic:
                            decision=dict(diagnostic,retry_repeats=shorter.repeats if shorter else 1,
                                          retry_s=shorter.seconds if shorter else window.interval)
                            failure['renewal_failure']=detail['renewal_failure']=decision
                    put(failed/'failure.json',failure)
                    publish(cp,'REJECTED',trial_s=end,error=failure['error'],**detail)
                    if (fixed or end-clock<=LIMITS['minimum_s'] or (residence and isinstance(exc,ContactInvariant)) or
                            (finite_rate and coupling.permanent_failure(exc))):
                        raise
                    # A rejected growth trial counts only if the corresponding half
                    # step subsequently commits; the cause does not change that fact.
                    rejected=end-clock
                    factor=resolution_retry['factor'] if resolution_retry else .5
                    dt = max(LIMITS['minimum_s'],(end-clock)*factor)
                    if window is not None and not residence:
                        resolved=window.interval
                        window=shorter
                        dt=window.seconds if window else resolved
                    # Alignment can restore the rejected endpoint when splitting
                    # would strand less than one minimum step before a switch.
                    retry = step_clock.plan(clock,step_end,dt,LIMITS,strict_min=bool(passage))
                    if retry.end_s >= end:
                        raise
                    proposal=retry
                    end = retry.end_s
                    continue
                # Storage failure cannot be repaired by reducing the physical step.
                if end==0 or end==stage['end_s'] or target.endpoint_faces is not None:
                    from .gem_faces import save
                    save(d/'state',target.endpoint_faces,target.model['shape_zyx'])
                    target.endpoint_faces=None
                if adaptive_history and not finite_rate and end<stage['end_s']:
                    save_growth(d/'state',previous,hold,end-clock,rejected,
                                maximum=LIMITS['maximum_s'],window=legacy_window)
                cp = commit(store,target,d,interval)
                grid=target
                grid.expected = grid.head()
                cp.verify()
                break
