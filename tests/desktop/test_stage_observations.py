"""Temporary analytical tables only. These tests never register a sample."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from frreact_desktop.core import stage_responses as export


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name)
        mock=patch.object(export,'STUDY',root)
        mock.start()
        self.addCleanup(mock.stop)
        self.folder=root/'observations/geohistory'
        self.folder.mkdir(parents=True)
        self.job=dict(kind='geohistory',id='trial',scenario_sha256='q',observation_stage='W')
        self.stages={}
        self.series=[]
        for i,fluid in enumerate('GWN',1):
            row=dict(scope='geohistory',sample='a',task='trial',backend='PETSc',A0='abc',database_sha256='db',
                stage=str(i),fluid=fluid,time_s=str(i*100),checkpoint=fluid,stage_start='0GW'[i-1],
                checkpoint_sha256=fluid+'digest',observation_node=str(fluid=='W'),observation_stage='W')
            self.series.append(row)
            self.stages[fluid]=dict(marker=dict(stage=i,elapsed_s=i*100,checkpoint=fluid,fluid=fluid),
                                    feedback=[row],previous=row['stage_start'],minerals=[],elements=[],hosts=[])
        self.publish(self.series[1])

    def publish(self,node):
        files={}
        value=dict(kind='oxide',analyte='MgO',basis='total_dry_solid',unit='wt%')
        observed=node|value|dict(source='rock',location='r2',field='MgO',role='validation',support='same_volume',
            qualifier='below_limit',raw='BDL',source_sha256='rock-hash',csv_cell='',model='0.06',upper='0.04',
            lower='',model_minus_observed='',comparison='at_or_above_limit')
        for name,rows in [('model.csv',[r|value|dict(A0_value='0.03',end_value='0.06',from_A0='0.03') for r in self.series]),
                          ('observations.csv',[observed])]:
            path=self.folder/name
            with path.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            files[name]=sha256(path.read_bytes()).hexdigest()
        tasks={'trial':dict(state='verified',response_sha256='hash',observations=1,reason='')}
        data=json.dumps(dict(schema='frreact.observation-comparison/1',scope='geohistory',scenario_sha256='q',
                             tasks=tasks,files=files)).encode()
        (self.folder/'manifest.json').write_bytes(data)
        self.state={'observation_comparison':dict(tasks=tasks,sha256=sha256(data).hexdigest())}

    def bind(self):
        export._composition(self.job,self.stages,'hash',self.state)

    def test_node_is_fixed_after_last_stage(self):
        self.bind()
        self.assertEqual([len(r['observations']) for r in self.stages.values()],[0,1,0])
        self.assertEqual(self.stages['W']['observations'][0]['raw'],'BDL')

    def test_changed_csv_and_different_volume(self):
        (self.folder/'observations.csv').write_bytes(b'')
        with self.assertRaises(ValueError):
            self.bind()
        for row in (self.series[0],self.series[1]|dict(sample='b'),self.series[1]|dict(observation_stage='G')):
            self.publish(row)
            with self.assertRaises(ValueError):
                self.bind()
        self.assertFalse(any('composition' in r for r in self.stages.values()))

    def test_node_and_limit_in_qt(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        from frreact_desktop.ui import stage_responses as ui
        app=QApplication.instance() or QApplication([])
        self.bind()
        with patch.object(ui,'stage_responses',return_value=list(self.stages.values())):
            page=ui.StageResponsePage()
            page.load(self.job)
            page.view.setCurrentIndex(page.view.findData('observations'))
            self.assertFalse(page.copy.isEnabled())
            self.assertIn('预登记的 W',page.note.text())
            page.stage.setCurrentIndex(1)
            page.search.setText('检出限')
            self.assertEqual(page.table.item(0,1).text(),'BDL')
            self.assertEqual(page.table.item(0,4).text(),'—')
            self.assertEqual(page.table.item(0,5).text(),'达到或超过检出限')
            page.copy.click()
            self.assertIn('rock-hash',app.clipboard().text())
            page.load(dict(kind='benchmark'))
            self.assertEqual(page.view.findData('observations'),-1)
            page.close()
