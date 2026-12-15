"""A stage table can never silently resolve to a live field or another run."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from frreact_desktop.core.stage_responses import digest, mineral_field


class StageNavigationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'field'
        self.path.write_bytes(b'known content')
        self.catalog = Mock()
        ends = [dict(stage=i, checkpoint=p, checkpoint_sha256=p+'-sha', cold_verified=True,
                     elapsed_s=y*31557600) for i,(p,y) in enumerate(zip('GWN',[100,600,700]),1)]
        self.job = dict(id='test', endpoints=ends, a0='zero', database_sha256='db',
                        accepted_clock_s=ends[-1]['elapsed_s'])
        self.catalog.run_params.return_value = dict(live=self.job, physical_plan=dict(package_sha256='pkg',
            parent=dict(checkpoint='zero',checkpoint_sha256='zero-sha')))
        self.stage = dict(marker=ends[1], previous='G', change_sha256=digest(self.path),
                          minerals=[dict(mineral=p, task='test', checkpoint='W', database_sha256='db',
                                         A0='zero') for p in ('Quartz','Albite')])
        self.rows = []
        self.keys = []
        for cid,y in [('zero',0),('G',100),('W',600),('N',700),('live',602),('change',600)]:
            delta = cid=='change'
            views = {}
            for i,p in enumerate(('Quartz','Albite')):
                key = f'stage_{p}_mol' if delta else f'mineral_{p}_stock_mol'
                views[key] = dict(member='stage_mol' if delta else 'mineral_stock_mol', component=i, unit='mol')
                self.keys.append(dict(key=key))
            identity = dict(stage_start='G',stage_end='W') if delta else dict(
                accepted_checkpoint=cid, manifest_sha256=cid+'-sha', package_sha256='pkg')
            meta = dict(**identity, npz_views=views, sha256=digest(self.path), axis_order='ZYX', database_sha256='db')
            self.rows.append(dict(id=cid, run_id='run', time_s=y*31557600, path=str(self.path),meta_json=json.dumps(meta)))
        self.catalog.field_sets.return_value = self.rows
        self.catalog.variables.return_value = self.keys

    def choose(self, basis='change', name='Albite'):
        return mineral_field(self.catalog, 'run', self.stage, name, basis)

    def test_same_time_different_quantities(self):
        for basis,cid in [('change','change'),('end','W'),('start','G'),('A0','zero')]:
            source = self.choose(basis)
            self.assertEqual(source['field_set_id'], cid)
            self.assertEqual(source['variable'], 'stage_Albite_mol' if basis=='change' else 'mineral_Albite_stock_mol')

    def test_unverified_or_ambiguous(self):
        self.assertRaises(ValueError,self.choose,'end','Unknown')
        self.assertRaises(ValueError,self.choose,'missing')
        self.rows.append(self.rows[-1])
        self.assertRaises(ValueError,self.choose)
        self.rows.pop()
        self.job['endpoints'][0]['cold_verified'] = False
        self.assertRaises(ValueError,self.choose)
        self.job['endpoints'][0]['cold_verified'] = True
        self.job['endpoints'][1]['cold_verified'] = False
        self.assertRaises(ValueError,self.choose,'end')

    def test_wrong_field(self):
        row = self.rows[-1]
        original = json.loads(row['meta_json'])
        for change in (dict(stage_start='zero'),dict(axis_order='XYZ'),dict(database_sha256='other'),
                       dict(sha256='bad'),dict(accepted_checkpoint='W'),dict(source_unavailable=1)):
            with self.subTest(change=change):
                row['meta_json'] = json.dumps(original | change)
                self.assertRaises(ValueError,self.choose)
        original['npz_views']['stage_Albite_mol']['component'] = 0
        row['meta_json'] = json.dumps(original)
        self.assertRaises(ValueError,self.choose)

    def test_no_fallback(self):
        self.rows.pop()
        self.assertRaises(ValueError,self.choose)
        self.rows[2]['run_id'] = 'other'
        self.assertRaises(ValueError,self.choose,'end')
        self.path.write_bytes(b'wrong content')
        self.assertRaises(ValueError,self.choose,'start')
        self.assertRaises(ValueError,self.choose,'A0')
