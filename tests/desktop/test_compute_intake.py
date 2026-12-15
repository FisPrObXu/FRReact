"""GUI actions only touch disposable catalogues. No systemd or MPI calls."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from frreact_desktop.core import geo_request
from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.object_model import Run
from frreact_desktop.tools import submit_geohistory as runner


class Manager(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        from frreact_desktop.ui.context import AppContext
        from frreact_desktop.ui.compute_manager import ComputeManagerPage
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.catalog=Catalog(self.root/'local.db')
        self.addCleanup(self.catalog.close)
        with patch('frreact_desktop.paths.PROJECTS_DIR',self.root/'projects'):
            self.context=AppContext(self.catalog)
        project,_=self.context.project_service.create_synthetic_project('sort')
        for key,size in [('a',100),('b',25),('c',5)]:
            self.catalog.upsert_run(Run(id=key,name='group '+str(size),project_id=project.id,
                                        grid=str(size),kind='synthetic',status='COMPLETED'))
        with patch('frreact_desktop.ui.compute_manager.frreact_source_root',return_value=self.root):
            self.page=ComputeManagerPage(self.context)
        self.addCleanup(self.page.close)

    def test_sort_and_delete(self):
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QInputDialog
        table=self.page.table
        table.sortItems(4,Qt.AscendingOrder)
        self.assertEqual([table.item(i,4).text() for i in range(3)],['5','25','100'])
        table.selectRow(0)
        table.sortItems(0,Qt.DescendingOrder)
        self.page.refresh()
        self.assertEqual(self.page.run_ids(),['c'])
        with patch.object(QInputDialog,'getText',return_value=('',False)):
            self.page.delete_button.click()
        self.assertIsNotNone(self.catalog.get_run('c'))
        with patch.object(QInputDialog,'getText',return_value=('删除',True)):
            self.page.delete_button.click()
        self.assertIsNone(self.catalog.get_run('c'))
        self.assertEqual(table.rowCount(),2)
        self.assertFalse(self.page.delete_button.isEnabled())
        self.assertFalse(self.page.detail.toPlainText())

    def test_schedule_seconds(self):
        from PySide6.QtCore import Qt
        from frreact_desktop.ui.compute_manager import TaskCell
        table=self.page.schedule
        table.setSortingEnabled(False)
        table.setRowCount(3)
        for j,(label,value) in enumerate([('100 年',3155760000),('4 天',345600),('—',None)]):
            table.setItem(j,4,TaskCell(label,True,value))
        table.setSortingEnabled(True)
        table.sortItems(4,Qt.AscendingOrder)
        self.assertEqual([table.item(j,4).text() for j in range(3)],['4 天','100 年','—'])

    def test_form_edit_invalidates_submission(self):
        from frreact_desktop.ui.geo_start import StartHistory
        with patch.object(geo_request,'VAR_DIR',self.root),patch.object(geo_request,'preparation',return_value={'sample':'sample'}):
            dialog=StartHistory({})
            self.addCleanup(dialog.close)
            dialog.start.setEnabled(True)
            dialog.path=self.root
            dialog.editors['hole'].setText('H1')
            self.assertFalse(dialog.start.isEnabled())
            self.assertIsNone(dialog.path)
            dialog.save.click()
            self.assertEqual(json.loads(dialog.draft.read_bytes())['hole'],'H1')
            with patch.object(geo_request,'reviewed',return_value={}):
                dialog.check.click()
            self.assertIn('孔段',dialog.status.text())


class Intake(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.base=dict(sample="fixture",sources={},initialization={},a0={'path':''})
        self.data={k:'test' for k in geo_request.FIELDS}
        self.data.update(observation_stage='W')
        for key in geo_request.SOURCES:
            p=self.root/(key+'.csv')
            p.write_text('fixture')
            self.data[key]=str(p)

    def test_immutable_evidence(self):
        with patch.object(geo_request,'RUNTIME_HOME',self.root),patch.object(runner,'ROOT',self.root),\
                patch.object(geo_request,'INTAKE',self.root/'intake'),\
                patch.object(geo_request,'reviewed',side_effect=lambda s:json.loads(json.dumps(self.base))):
            path=geo_request.request({},self.data)
            self.assertEqual(path,geo_request.request({},self.data))
            model=runner.load(path)
            self.assertEqual(model['observation_stage'],'W')
            self.assertEqual(self.base['sources'],{})
            file=self.root/model['sources']['whole_rock']['path']
            file.write_text('changed')
            with self.assertRaisesRegex(ValueError,'原件'):
                runner.load(path)
            with self.assertRaisesRegex(ValueError,'观测节点'):
                geo_request.request({},dict(self.data,observation_stage='B'))

    def test_idle(self):
        queue=dict(policy='run_to_target',active=None,cases={'x':dict(state='COMPLETED')})
        runner.idle(queue,[])
        for change in [dict(active='x'),dict(shared_fault='y'),dict(cases={'x':dict(state='QUEUED')}),
                       dict(geology_order=['x'])]:
            with self.assertRaises(ValueError):
                runner.idle(queue|change,[])

    def test_handoff_and_cold_failure(self):
        # The real CLI uses two nested locks. All side effects and native calls
        # here are in memory or in a disposable directory.
        import fcntl
        root=self.root
        registry=root/'regs'
        queue=root/'queue'
        registry.write_text('[]')
        queue.write_text(json.dumps(dict(policy='run_to_target',active=None,cases={})))
        label=root/'label'
        label.write_bytes(b'old')
        key='geo-'+'x'*16
        row=dict(task={'id':key},record=self.base|{'a0':{'path':'cold'}},
                 sources={label.name:runner.sha(label.read_bytes())})
        calls=[]
        def fake_build(record,folder):
            calls.append('build')
            folder.mkdir(parents=True)
            (folder/'sample.json').write_text(json.dumps(row['record']))
        def append(rows,entry):
            calls.append('append')
            rows.append(entry)
            return True
        sim=SimpleNamespace(build=fake_build,inspect_specimen=lambda r:None)
        modules={'frreact_registered.completion_queue':SimpleNamespace(CONTROL=root,QUEUE=queue,SLOT=root/'slot',PAUSE=root/'pause',STUDY=root),
                 'frreact_registered.study_window':SimpleNamespace(checked_contract=lambda:True),
                 'frreact_registered.geohistory_initial':sim,
                 'frreact_registered.geohistory_registration':SimpleNamespace(REGISTRY=registry,append_registration=append,task_id=lambda _:key,
                    preflight=lambda model:row,observation_intake=lambda model:True,fingerprint=lambda _:key[4:]),
                 'project_results.store':SimpleNamespace(_path_lock=lambda *a,**kw:nullcontext(),
                    _write_json=lambda p,d:p.write_text(json.dumps(d)))}
        with patch.dict(sys.modules,modules),patch.object(runner,'load',return_value=self.base),\
             patch.object(runner,'LABEL',label),patch.object(runner.subprocess,'run') as wake:
            report=Mock()
            with patch.object(sim,'build',side_effect=ValueError('cold failure')):
                with self.assertRaisesRegex(ValueError,'cold failure'):
                    runner.run(root/'q',self.base,report)
            self.assertEqual(runner.read(registry),[])
            wake.assert_not_called()
            runner.run(root/'q',self.base,report)
            runner.run(root/'q',self.base,report)
            self.assertEqual(runner.read(registry),[row])
            self.assertEqual(calls,['build','append'])
            self.assertEqual(wake.call_count,2)
            self.assertEqual(wake.call_args.args[0][-1],'frreact-completion.service')
