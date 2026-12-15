"""Read-only checks for stage changes in a disposable catalog of endpoints."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from frreact_desktop.core import stage_responses as core


class InheritanceTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        change=patch.object(core,'STUDY',root)
        change.start()
        self.addCleanup(change.stop)
        self.folder=root/'responses/task/inheritance/through-N'
        self.folder.mkdir(parents=True)
        self.job=dict(id='task',sample='sample',kind='geohistory',a0='original',
                      database_sha256='database',scenario_sha256='scenario')
        self.tables={}
        self.payload={v:[] for v in core.INHERITANCE_VIEWS.values()}
        for i,(fluid,cid) in enumerate(zip('GWN','123'),1):
            parent='original' if i==1 else str(i-1)
            ident=dict(task='task',sample='sample',scope='geohistory',backend='PETSc',A0='original',
                       database_sha256='database',stage=str(i),fluid=fluid,time_s=str(100*i),
                       stage_start=parent,checkpoint=cid)
            marker=dict(stage=i,elapsed_s=100*i,fluid=fluid,checkpoint=cid)
            self.tables[cid]=dict(marker=marker,previous=parent,minerals=[dict(mineral='Quartz')],
                                  feedback=[ident|dict(checkpoint_sha256='digest')])
            values=ident|dict.fromkeys(core.CHANGE_VALUES,'0')|dict(sites='4',unit='mol')
            self.payload['minerals'].append(values|dict(mineral='Quartz',native='Quartz(alpha)'))
            self.payload['elements'].append(values|dict(element='Si'))
            for field in ('pore','throat_fill','qz','qy','qx'):
                self.payload['hydraulics'].append(values|dict(field=field,unit='Q' if field[0]=='q' else 'm3'))
        self.save()

    def save(self):
        files={}
        for name,rows in self.payload.items():
            path=self.folder/(name+'.csv')
            with path.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            files[path.name]=sha256(path.read_bytes()).hexdigest()
        status=dict(through='N',stages=3,time_s=300,rows={k:len(v) for k,v in self.payload.items()})
        meta=status|dict(schema='frreact.stage-inheritance/1',task='task',sample='sample',A0='original',
                         checkpoints=list(self.tables),database_sha256='database',response_sha256='response',
                         sources=dict(scenario='scenario'),files=files)
        blob=json.dumps(meta).encode()
        (self.folder/'manifest.json').write_bytes(blob)
        self.state=dict(stage_inheritance={'task':status|dict(state='verified',checkpoint='3',
                                                            sha256=sha256(blob).hexdigest())})

    def load(self):
        core._inheritance(self.job,self.tables,'response',self.state)

    def test_damaged_or_stale_table_is_never_partly_attached(self):
        (self.folder/'hydraulics.csv').write_text('changed')
        with self.assertRaises(ValueError):
            self.load()
        original=self.payload['elements'][1]
        for replacement in (dict(task='other'),dict(A0='other'),dict(stage_start='original'),
                            dict(time_s='301'),dict(database_sha256='other'),dict(gain='nan')):
            self.payload['elements'][1]=original|replacement
            self.save()
            with self.assertRaises(ValueError):
                self.load()
        self.assertTrue(all('mineral_change' not in item for item in self.tables.values()))

    def test_stage_switch_and_copy(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        from frreact_desktop.ui import stage_responses as ui
        app=QApplication.instance() or QApplication([])
        self.load()
        for item in self.tables.values():
            item['minerals']=[]
        with patch.object(ui,'stage_responses',return_value=list(self.tables.values())):
            page=ui.StageResponsePage()
            page.load(self.job)
            page.view.setCurrentIndex(page.view.findData('flow_change'))
            self.assertEqual(page.table.rowCount(),5)
            self.assertIn('A0 至 N 末',page.note.text())
            page.search.setText('孔喉')
            self.assertEqual(page.table.rowCount(),1)
            self.assertEqual(page.table.item(0,1).text(),'m³')
            page.stage.setCurrentIndex(0)
            self.assertIn('只有一个阶段',page.note.text())
            page.stage.setCurrentIndex(1)
            page.view.setCurrentIndex(page.view.findData('mineral_change'))
            self.assertEqual(page.table.item(0,0).text(),'Quartz')
            self.assertEqual(page.note.toolTip(),'original → 2')
            page.copy.click()
            item,=csv.DictReader(app.clipboard().text().splitlines(),delimiter='\t')
            self.assertEqual([item[k] for k in ['A0','stage_start','checkpoint','fluid']],['original','1','2','W'])
            self.assertEqual(item['inheritance_sha256'],self.state['stage_inheritance']['task']['sha256'])
            page.load(dict(kind='benchmark'))
            self.assertTrue(all(page.view.findData(view)==-1 for view in core.INHERITANCE_VIEWS))
            page.close()
