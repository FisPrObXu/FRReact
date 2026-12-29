import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
import numpy as np

from frreact_desktop.core import ct_snapshots as snap
from frreact_desktop.ui import language
from geochemistry.v250.rm_ht_reaction import Reactor


class FieldTimes(unittest.TestCase):
    def test_passage_does_not_register_a_subminimum_event(self):
        import math
        from geochemistry.v250.gem_coupling_clock import passage_profile
        req=dict(plan=dict(mineral_kinetics=dict(wetted={},passage=passage_profile(.01))),
                 schedule=[dict(end_s=10*snap.YEAR)])
        t=268435455.9999999
        with self.assertRaises(ValueError):
            snap.times(req,[t+60.],t)
        legal=math.nextafter(t+60.,math.inf)
        self.assertEqual(snap.times(req,[legal],t),[legal])

    def test_catalog_commit_may_follow_head_rotation(self):
        from hashlib import sha256
        from frreact_desktop.core.gem_progress import published_generation
        with TemporaryDirectory() as folder:
            p=Path(folder)
            req={'plan':{'model':{}}}
            heads=[]
            for key,t,parent in [('f'*32,3.,'a'*32),('a'*32,2.,None)]:
                path=p/'checkpoints'/key
                path.mkdir(parents=True)
                data=json.dumps(dict(id=key,clock_s=t,parent=parent,
                                     metadata=dict(model=dict(request=p.name)))).encode()
                (path/'manifest.json').write_bytes(data)
                heads.append(dict(id=key,sha256=sha256(data).hexdigest()))
            head=p/'checkpoints/HEAD.json'
            head.write_text(json.dumps(heads))
            self.assertEqual(published_generation(p,req,2.)[0],heads[1])
            with self.assertRaises(ValueError):
                published_generation(p,req,4.)
            heads[0]['sha256']='0'*64
            head.write_text(json.dumps(heads))
            with self.assertRaises(ValueError):
                published_generation(p,req,2.)

    def test_flushed_probe_is_limited_and_reversible(self):
        from geochemistry.v250.gem_coupling_clock import recover_growth
        def step(last,dt=100.,change=.004):
            r=dict(duration_s=dt,phase_rate_change=change,effluent_change=.001,
                   mineral_mol_s=[-.01],turnover=5.,hold=0,load=.01,limiter='PI',next_s=2*dt)
            recover_growth(r,last)
            return r
        prior=dict(flushed_cutback=True)
        for _ in range(5):
            prior=step(prior)
            self.assertEqual(prior['next_s'],100.)
        test=step(prior)
        self.assertEqual(test['next_s'],105.)
        failed=step(test,105.,.05)
        self.assertEqual(failed['next_s'],100.)
        self.assertEqual(failed['probe_wait'],12)
        self.assertEqual(step(dict(flushed_cutback=True,duration_s=100.),105.,.04)['next_s'],100.)
        self.assertEqual(step(prior,80.)['next_s'],100.)
        self.assertEqual(step(prior,80.,.04)['next_s'],80.)
        good=step(test,105.)
        self.assertEqual(good['next_s'],105.)
        self.assertEqual(step(step(good,105.),105.)['next_s'],110.25)

    def test_units_boundaries_and_duplicates(self):
        req=dict(plan={'mineral_kinetics':{'wetted':{}}},schedule=[dict(end_s=snap.YEAR)])
        times=snap.parse('0, 3d, 2天, 0.5yr, 3, 1年')
        self.assertEqual(snap.times(req,times),[172800.,259200.,snap.YEAR/2])
        for bad in ('-1d','nan','100h','20.3d1d','1.1yr','1d,86401s'):
            with self.assertRaises(ValueError):
                snap.times(req,snap.parse(bad))
        with self.assertRaises(ValueError):
            snap.times(req,[snap.DAY],snap.DAY)
        with TemporaryDirectory() as folder:
            root=Path(folder)
            self.assertIsNone(snap.boundary(root))
            (root/snap.FILE).write_text(json.dumps(dict(version=1,request=root.name,seconds=[150.,200.])))
            observe=snap.boundary(root)
            self.assertEqual(observe(80.,300.,1.),150.)
            self.assertEqual(observe(150.,300.,1.),200.)
            self.assertEqual(observe(200.,300.,1.),300.)

    def test_field_captions(self):
        from frreact_desktop.ui.accepted_history import INTERVAL_FIELDS,MATERIAL_FIELDS
        for label in [*INTERVAL_FIELDS.values(),*MATERIAL_FIELDS.values()]:
            self.assertFalse(language.HAN.search(language.english(label)),label)
        for src,en in [('钛铁矿','Ilmenite'),('金红石','Rutile'),('黄铁矿','Pyrite'),('磁铁矿','Magnetite')]:
            self.assertEqual(language.english(src),en)
        for label in ('Al 移动水储量 [mol]','water_tracer 膜水储量 [mol]',
                      '储水后绝压 [Pa]','移动水反应末 pH','膜水反应末 pH',
                      'Albite 可反应库存 [mol]','Rutile 孔喉库存 [mol]','剩余孔容 [m³]'):
            self.assertFalse(language.HAN.search(language.english(label)))

    def test_monitor_uses_committed_clock_only(self):
        from frreact_desktop.core.ct_step_monitor import summary,describe
        with TemporaryDirectory() as folder:
            p=Path(folder)
            key='a'*32
            records=[dict(event=k,checkpoint=key,elapsed_s=i,accepted_s=t)
                     for i,(k,t) in enumerate([('ACCEPTED',10.),('REJECTED',10.),('ACCEPTED',20.),('TRIAL',20.)])]
            (p/'ledger.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records)+'{"event":')
            c=dict(duration_s=10.,next_s=10.5,limiter='rate_probe',quiet_commits=0,probe_wait=6)
            d=dict(clock_s=20.,checkpoint=key,reaction_clock=c,throughflow=dict(turnover=3.),
                   peak_capacity_fraction=[.1],storage_residual_mol=[1.e-20])
            (p/'balances').mkdir()
            (p/'balances'/(key+'.json')).write_text(json.dumps(d))
            self.assertFalse(summary(p,30.))
            stats=summary(p,20.)
            self.assertEqual(stats['rejections'],1)
            self.assertIn('试探增步',describe(stats))
            self.assertFalse(language.HAN.search(describe(stats,True)))

    def test_seed_and_active_mass(self):
        class Case(Reactor):
            def __init__(self):
                self.cell=SimpleNamespace(labels_phase=['A','B'])
                self.stoich=np.eye(2)
                self.calls=[]
            def solve(self,z,solid,guess):
                self.calls.append((z,solid,guess))
                if len(self.calls)<3:
                    raise ValueError('failed')
                return SimpleNamespace(delta=np.zeros(2))
            def reset(self):
                pass
        c=Case()
        v=np.array([1.e-12,0.])
        solid={'A':(1.e-12,True),'B':(2.,False)}
        out=c.seeded(v,solid,(4.,-1.,{'A':-23.}))
        self.assertEqual(c.calls[1][2],(4.,-1.))
        self.assertEqual(c.calls[-1][1],{'B':(2.,False)})
        np.testing.assert_array_equal(c.calls[-1][0]+out.delta@c.stoich,v)
        self.assertEqual(solid['A'],(1.e-12,True))
