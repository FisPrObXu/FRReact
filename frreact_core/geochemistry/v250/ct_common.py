"""Fresh common CT input and one advective interval. No production clock."""
from dataclasses import replace
from pathlib import Path
import numpy as np

from .ct_inlet import CTParent,feed_vector,hashfile,load
from .gem_ct_feedback import material_from_projection
from .gem_system import fingerprint,require
from .capacity_extension import ReactionOwners


class CommonGrid:
    # Reuse identical PETSc setup, physical feedback and tracer transport.
    split,prepare,hydraulics,move = CTParent.split,CTParent.prepare,CTParent.hydraulics,CTParent.move

    def __init__(self, config, previous=None):
        p = self.p = config
        self.initial_files = paths = {k:Path(v['path']) for k,v in p['inputs'].items()}
        self.check_head()
        self.initial = initial = load(paths['initial'])
        self.model = m = p['model']
        self.table = doc = p['table']
        from .gem_design import require_ct_permissions
        self.permissions_by_phase = require_ct_permissions(m)
        require(m['scope']=='CT_DIAGNOSTIC' and initial['sample']==p['sample']
                and initial['grid_sha256']==hashfile(paths['grid'])==m['grid']
                and initial['ct_array_sha256']==hashfile(paths['labels'])
                and initial['source_template_sha256']==hashfile(paths['template'])
                and doc['T_K']==573.15 and doc['P_Pa']==2.e7,'Unexpected common CT')
        with np.load(paths['grid'],allow_pickle=False) as f:
            self.g = g = dict(f)
        self.labels = np.fromfile(paths['labels'],dtype=np.uint8).reshape((300,)*3)
        self.flow = load(paths['flow'])
        self.inp = load(paths['template'])['parameters']
        self.dissolve = m['dissolution_only']
        self.target = int(g['film_label'])
        self.reference = original = material_from_projection(g,doc,self.inp['config'],
                    aliases=p['aliases'],dissolution_only=self.dissolve,
                    permissions=self.permissions_by_phase)
        self.mass = next(r['mass_kg_mol'] for r in doc['species'] if r['key']=='H2O(aq)')
        self.keys = m['components']
        self.phases = list(original.phases)
        self.site = self.inp['target']
        self.vectors = {k:feed_vector(load(paths[k]),self.keys,300) for k in ('W','G')}
        self.permissions = dict(p['permissions'])
        self.previous = previous
        if previous is None:
            self.end = 0
            self.material = original
            self.layout = layout = self.split(original)
            self.aq = self.vectors['W']*(1000.*layout.volume_m3[:,None])
            self.dose = layout.volume_m3/load(paths['W'])['thermal']['300']['solution_m3']
            self.old = dict(pressure_Pa=np.full(layout.n_mobile,doc['P_Pa']),
                            throat_mol=np.zeros((layout.n_mobile,2)))
            self.permissions['film'] = ['Quartz','Anhydrite','Halite']
            self.parent = fingerprint([p['inputs'],m['table'],self.permissions])
        else:
            self.end = p['interval_s']
            self.parent = hashfile(previous/'trial.npz')
            self.feedback = load(previous/'feedback.json')
            proposal = load(previous/'transport.json')
            with np.load(previous/'trial.npz',allow_pickle=False) as f:
                self.old = old = dict(f)
            self.material = replace(original,stock=old['solid_mol'])
            self.layout = layout = self.split(self.material)
            self.aq = old['trial_mol']
            self.dose = self.aq[:,0]*self.mass
            require(proposal['trial_s']==self.end and proposal['accepted_s']==0
                    and proposal['steps']==p['steps'] and proposal['names']==self.keys
                    and self.feedback['chemical_time_s']==0 and self.feedback['bath']=='W'
                    and self.feedback['grid']==m['grid'] and old['phase'].tolist()==self.phases
                    and old['components'].tolist()==self.keys and (self.aq>=0.).all()
                    and np.array_equal(old['volume_m3'],layout.volume_m3)
                    and np.array_equal(old['film_cells'],layout.cells),'Wrong first transport parent')
            delta = self.aq.sum(0)-old['storage_mol'].sum(0)-proposal['inlet_mol']+proposal['outlet_mol']
            require(np.array_equal(delta,proposal['residual_mol']) and
                    (abs(delta)<=2.e-10*(old['storage_mol'].sum(0)+np.abs(proposal['inlet_mol'])+1.e-20)).all(),
                    'Invalid advective proposal')
        n = layout.n_mobile
        self.shared = ReactionOwners.from_material(self.material,layout,self.target).shared_body_capacity()
        allowed = self.shared.precipitate[:n,0].any(axis=1)
        require(np.array_equal(allowed,g['initial_mol'].sum(axis=1)>0)
                and np.array_equal(g['film_parent'],layout.cells) and (self.dose>0.).all(),
                'Wrong mobile partition')
        self.groups = dict(rock=np.flatnonzero(allowed),inert=np.flatnonzero(~allowed),
                           film=np.arange(n,len(self.aq)))

    def check_head(self):
        require(all(hashfile(path)==self.p['inputs'][k]['sha256'] for k,path in self.initial_files.items()),
                'Changed registered CT input')
        if getattr(self,'previous',None) is not None:
            require(hashfile(self.previous/'trial.npz')==self.parent,'Changed physical parent')

    def jobs(self,group,indices):
        names = self.permissions[group]
        pos = [self.phases.index(k) for k in names]
        missing = [k for k in range(len(self.phases)) if k not in pos]
        require(not np.any(self.shared.stock[np.ix_(indices,missing)]),'Unclaimed material')
        for i in indices:
            dose = self.dose[i]
            fluid = dict(zip(self.keys[1:],(self.aq[i,1:]/dose).tolist(),strict=True))
            solid = dict(zip(names,(self.shared.stock[i,pos]/dose).tolist(),strict=True))
            yield fluid,solid
