"""Periodic native Darcy feedback for the registered project history worker."""
from contextlib import nullcontext
import json
import math
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from geochemistry.v200.simulation import registered_input
from project_results.store import _write_json, sha256_file
from . import cadence, directed_faces, history, mineral_basis

MODE = 'project_R1_fine'
SCENARIO = 'v250_periodic_native_feedback'
REPORT = 'diagnostics/native_feedback.json'
PROJECTION = 'baseline-relative-phase-volume/1'


def numbered_tick(time_s, period_s):
    tolerance = 8 * math.ulp(max(time_s, period_s))
    return math.floor((time_s+tolerance)/period_s)


def _stock_identity(stock):
    return sha256(np.ascontiguousarray(stock,dtype='<f8').tobytes()).hexdigest()


class NativeFeedback:
    """Project cumulative phase change against the declared native baseline.

    The spatial allocation is reconstructed from the baseline at each solve.
    It is a constitutive model for the coarse net phase change.
    """
    def __init__(self, reg, run, grid, cfg, source):
        from . import project_pipeline as pipeline

        self.reg = reg
        self.hydraulic_slot = nullcontext
        self.db = reg.store
        self.project = reg.project_id
        self.run = run
        self.grid = grid
        self.cfg = cfg
        self.source = source
        self.period = cadence.validate_period(cfg['feedback']['feedback_interval_s'])
        self.materials = cfg['classes']
        self.factor = cfg['chemistry']['factor']
        self.shape = source['water_m3'].shape
        self.raw_ref, self.labels = pipeline.labels(reg,cfg['layer'])
        self.mask_ref, _ = history.load_layer(reg,'roi')
        if self.raw_ref['sha256'] != cfg['classification_version']:
            raise ValueError('Native feedback requires the frozen classification version')
        self.baseline = history._read(reg,grid,'diagnostics/initial_grid.json')['hydraulic']
        self.axis=cfg['hydraulics']['axis']
        if self.baseline.get('axis','x')!=self.axis:
            raise ValueError('Native feedback pressure axis differs from its registered baseline')
        self.flow_ref, _ = registered_input(reg,self.baseline['flow_run'],pipeline.REVIEW)
        self.grid_ref, _ = registered_input(reg,grid,'fields/initial_grid.npz')
        self.voxel = float(np.prod(reg.spacing))
        basis = mineral_basis.from_source(source)
        self.phases = tuple(basis)
        self.phase_volumes = np.array(list(basis.values())) * (1e-6/self.voxel)
        self.base_stock = source['stock_mol']*self.phase_volumes
        self.initial_faces, self.info = self._read_baseline(pipeline.ROOT)
        self.fields = self.initial_faces
        self.last_tick = 0
        self.child = None

    def _read_baseline(self, root):
        path = root/self.baseline['path']
        if sha256_file(path)!=self.baseline['sha256']:
            raise ValueError('Initial native Darcy field changed')
        with np.load(path,allow_pickle=False) as src:
            self._check_axis(src)
            faces = directed_faces.project(src,self.shape,self.factor)
        return faces, dict(mode='R1-fine', source_kind='baseline', flow_run=self.baseline['flow_run'],
                           effective_K_m2=self.baseline['K_eff_m2'], face_array_sha256=self.baseline['sha256'])

    def _check_axis(self, fields):
        axis=fields['axis'].item() if 'axis' in fields.files else 'x'
        if axis!=self.axis:
            raise ValueError('Native feedback field carries a different pressure axis')

    def _read_result(self, child, expected=None):
        row = self.db.read_manifest(self.project,child)
        if (row['scenario_id']!=SCENARIO or row['status']!='COMPLETED'
                or row['parameters'].get('source_run_id')!=self.run):
            raise ValueError('Invalid native feedback dependency')
        doc = history._read(self.reg,child,REPORT)
        if expected and row['parameters'].get('projection_identity')!=expected:
            raise ValueError('Native feedback projection identity changed')
        _,path = registered_input(self.reg,child,'native/'+child+'.npz')
        with np.load(path,allow_pickle=False) as npz:
            self._check_axis(npz)
            faces = directed_faces.project(npz,self.shape,self.factor)
        return faces,doc

    def restore(self, info):
        self.last_tick = info['last_tick']
        self.child = info['flow_run']
        if self.child is not None:
            self.fields,self.info = self._read_result(self.child)
            if self.info['tick']>self.last_tick:
                raise ValueError('Feedback checkpoint time is inconsistent')

    def snapshot(self):
        return dict(last_tick=self.last_tick,flow_run=self.child)

    def update_due(self, time_s, stock_time_s, stock):
        tick = numbered_tick(time_s,self.period)
        if tick<=self.last_tick:
            return
        digest = _stock_identity(stock)
        if self.info.get('coarse_stock_sha256')==digest:
            self.last_tick = tick
            return
        if self.child is None and np.array_equal(stock,self.source['stock_mol']):
            self.last_tick = tick
            return
        self.child,self.fields,self.info = self._solve(tick,time_s,stock_time_s,digest,stock)
        self.last_tick = tick

    def use(self, water):
        return directed_faces.as_graph(water.reshape(self.shape),self.fields,axis=self.axis)

    def _solve(self, tick, time_s, stock_time_s, digest, stock):
        from . import fine_feedback, project_pipeline as pipeline

        hy = self.cfg['hydraulics']
        exponent = self.cfg['feedback']['permeability_exponent']
        key = pipeline.identity(dict(algorithm=PROJECTION, stock=digest, labels=self.raw_ref['sha256'],
            mask=self.mask_ref['sha256'], grid=self.grid_ref['sha256'], baseline=self.baseline['sha256'],
            source=self.run, tick=tick, time_s=time_s, stock_time_s=stock_time_s,
            materials=self.materials, exponent=exponent, hydraulics=pipeline.hydraulic_identity(hy),
            coordinates=self.reg.coordinates(), solver_sha256=pipeline.native_petsc_fingerprint(hy)))
        for row in self.db.list_runs(self.project,verify_dependencies=False):
            if (row['scenario_id']==SCENARIO and row['status']=='COMPLETED'
                    and row['parameters'].get('projection_identity')==key):
                child = row['run_id']
                faces,doc = self._read_result(child,key)
                return child,faces,doc

        child = self.db.create_run(self.project,scenario_id=SCENARIO,title=f'R1-fine · {time_s:g} s',
            run_type='flow',status='RUNNING',parameters=dict(source_run_id=self.run, source_grid_run_id=self.grid,
                tick=tick,time_s=time_s,coarse_stock_time_s=stock_time_s,projection_identity=key),
            input_hashes={self.raw_ref['path']:self.raw_ref['sha256'], self.mask_ref['path']:self.mask_ref['sha256'],
                f'results/{self.grid}/fields/initial_grid.npz':self.grid_ref['sha256'],
                f'results/{self.baseline["flow_run"]}/{pipeline.REVIEW}':self.flow_ref['sha256']})['run_id']
        try:
            folder = self.db.run_dir(self.project,child)/'native'
            folder.mkdir()
            phi,k,budget = fine_feedback.scatter(self.labels,self.materials,self.factor,self.base_stock,
                stock*self.phase_volumes,allowed=set(map(int,self.materials)),exponent=exponent,phase_names=self.phases)
            ppath,kpath = folder/'updated_phi.npy',folder/'updated_K_m2.npy'
            np.save(ppath,phi,allow_pickle=False)
            np.save(kpath,k,allow_pickle=False)
            del phi,k
            conf = folder/'native_input.json'
            _write_json(conf,dict(n=self.reg.shape[0],source_shape=self.reg.shape,dx=self.reg.spacing[0],
                mu=hy['viscosity_Pa_s'],dp=hy['delta_p_Pa'],native_phi=str(ppath),native_K_m2=str(kpath),
                **pipeline.native_petsc_input(hy)))
            command = [sys.executable,str(pipeline.HYD/'run_hydraulics.py'),'--project-input',str(conf),
                '--output-dir',str(folder),'--tag',child,'--rtol',str(hy['rtol']),
                '--ranks',str(self.cfg['resources']['ranks'])]
            self.db.save_diagnostic(self.project,child,'projection_budget.json',budget | dict(
                method=PROJECTION,voxel_m3=self.voxel,phase_order=list(self.phases),coarse_stock_sha256=digest,
                permeability_exponent=exponent,command=command,projection_identity=key))
            self.db.save_field(self.project,child,'input_coarse_stock.npy',stock)
            with self.hydraulic_slot():
                with (self.db.run_dir(self.project,child)/'logs/petsc.log').open('ab') as log:
                    subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
            path,meta = folder/f'{child}.npz',folder/f'{child}.json'
            solver = json.loads(meta.read_bytes())
            with np.load(path,allow_pickle=False) as native:
                self._check_axis(native)
                faces = directed_faces.project(native,self.shape,self.factor)
                expected_q = float(native['qin'])
            _,qin,qout,div = directed_faces.as_graph(self.source['water_m3'],faces,axis=self.axis)
            if (not np.isclose(qin,expected_q,rtol=1e-5,atol=1e-20)
                    or solver['converged_reason']<=0 or solver['true_rel_residual']>hy['rtol']):
                raise ValueError('Periodic native solve did not satisfy the stored hydraulic acceptance gates')
            artifacts = [self.db._describe_artifact(self.project,child,f,'native_feedback')
                         for f in (path,meta,conf,ppath,kpath)]
            self.db._commit_artifacts(self.project,child,artifacts)
            doc = dict(mode='R1-fine',source_kind='periodic_native_solve',flow_run=child,tick=tick,time_s=time_s,
                coarse_stock_time_s=stock_time_s,coarse_stock_sha256=digest,effective_K_m2=solver['K_eff'],
                inflow_m3_s=qin,outflow_m3_s=qout,interior_abs_divergence_m3_s=div,
                face_array_sha256=artifacts[0]['sha256'],face_projection=directed_faces.diagnostics(faces),
                true_rel_residual=solver['true_rel_residual'],native_shape_zyx=list(self.reg.shape))
            if self.axis!='x':
                doc['axis']=self.axis
            self.db.save_diagnostic(self.project,child,'native_feedback.json',doc)
            self.db.update_run(self.project,child,status='COMPLETED',
                               scientific_validity={'state':'NUMERICALLY_VERIFIED'})
            return child,faces,doc
        except Exception as error:
            self.db.update_run(self.project,child,status='FAILED',error=str(error))
            raise
