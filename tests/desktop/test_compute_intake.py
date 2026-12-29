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
        from PySide6.QtCore import QCoreApplication, QEvent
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
        self.addCleanup(QCoreApplication.sendPostedEvents, None, QEvent.DeferredDelete)
        self.addCleanup(self.page.deleteLater)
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
        with patch.object(QInputDialog,'getText',return_value=('delete',True)):
            self.page.delete_button.click()
        self.assertIsNone(self.catalog.get_run('c'))
        self.assertEqual(table.rowCount(),2)
        self.assertFalse(self.page.delete_button.isEnabled())
        self.assertFalse(self.page.detail.toPlainText())

    def test_creation_time_in_results_compute_and_live_queue(self):
        from datetime import datetime
        from PySide6.QtCore import Qt
        from frreact_desktop.core.rm_ht_queue import SOLVER
        from frreact_desktop.ui.results_explorer import ResultsExplorer
        from frreact_desktop.ui.language import english
        # Local dates differ from UTC dates. IDs and update order cannot sort these rows.
        dates={'a':'2026-12-23T22:03:04+00:00','b':'2026-12-24T05:03:04+08:00','c':None}
        for key,stamp in dates.items():
            self.catalog.execute("UPDATE runs SET created=?,solver=?,output_dir=? WHERE id=?",
                                 (stamp,SOLVER,str(self.root/key),key))
        with patch('frreact_desktop.ui.compute_manager.frreact_source_root',return_value=self.root):
            self.page.refresh()
        results=ResultsExplorer(self.context)
        self.addCleanup(results.deleteLater)
        self.addCleanup(results.close)
        results.scope.setCurrentIndex(results.scope.findData('all'))
        results.refresh()
        for table,position in ((self.page.table,2),(self.page.schedule,3),(results.table,2)):
            col=table.horizontalHeader().logicalIndex(position)
            self.assertEqual(table.horizontalHeaderItem(col).text(),'创建时间')
            self.assertEqual(english(table.horizontalHeaderItem(col).text()),'Created')
            table.sortItems(col, Qt.AscendingOrder)
            self.assertEqual([table.item(i,0).data(Qt.UserRole) for i in range(table.rowCount())],
                             ['b','a','c'])
            for i,key in enumerate(('b','a')):
                expected=datetime.fromisoformat(dates[key]).astimezone()
                self.assertEqual(table.item(i,col).text(),expected.strftime('%Y-%m-%d %H:%M:%S'))
                self.assertEqual(table.item(i,col).data(Qt.UserRole),expected.timestamp())
            self.assertEqual(table.item(2,col).text(),'—')
            table.sortItems(col,Qt.DescendingOrder)
            self.assertEqual(table.item(1,0).data(Qt.UserRole),'a')

    def test_failed_run_keeps_creation_date_after_rescan(self):
        from PySide6.QtWidgets import QDialog, QTableWidget
        from frreact_desktop.ui.results_explorer import ResultsExplorer
        row=self.catalog.get_run("a")
        self.catalog.execute("UPDATE runs SET created=? WHERE id='a'", ("2026-12-23T02:03:04",))
        self.catalog.upsert_run(Run(id="a",name=row["name"],project_id=row["project_id"],
                                    status="FAILED",created="2026-12-24T05:06:07"))
        results=ResultsExplorer(self.context)
        self.addCleanup(results.close)
        with patch.object(QDialog,"exec",autospec=True,return_value=0):
            results._show_failures()
        table=results.findChild(QDialog).findChild(QTableWidget)
        self.assertEqual(table.rowCount(),1)
        col=table.horizontalHeader().logicalIndex(2)
        self.assertEqual(table.item(0,col).text(),"2026-12-23 02:03:04")

    def test_flows_filter_without_registered_sample(self):
        from frreact_desktop.ui.results_explorer import ResultsExplorer
        self.catalog.execute("UPDATE runs SET solver=?, purpose='low', sample_id=NULL",
                             ("PETSc + MPI + GEMS3K",))
        page = ResultsExplorer(self.context)
        self.addCleanup(page.deleteLater)
        with patch("frreact_desktop.core.brothers.SAMPLES", {}):
            page.scope.setCurrentIndex(page.scope.findData("all"))
            self.assertEqual(page.table.rowCount(), 3)
            page.scope.setCurrentIndex(page.scope.findData("gem-flows"))
            page.refresh()
            self.assertEqual(page.table.rowCount(), 0)
            self.assertEqual(page._current_rows, [])
            page.scope.setCurrentIndex(page.scope.findData("all"))
            self.assertEqual(page.table.rowCount(), 3)

    def test_reorder_waiting_by_id_when_sorted_and_preserve_running(self):
        from PySide6.QtCore import Qt
        from frreact_desktop.core import rm_ht_queue as queue
        for i,key in enumerate("abc"):
            self.catalog.execute("UPDATE runs SET status=?,solver=?,params_json=?,output_dir=? WHERE id=?",
                ("RUNNING" if not i else "QUEUED",queue.SOLVER,
                 json.dumps(dict(dispatch=dict(priority=i,kind='rm-ht'),input=dict(sha256='keep'))),str(self.root/key),key))
        with patch('frreact_desktop.ui.compute_manager.frreact_source_root',return_value=self.root):
            self.page.refresh()
            table=self.page.schedule
            table.sortItems(1,Qt.DescendingOrder)
            self.page.select_runs(['c'])
            self.assertTrue(self.page.move_up.isEnabled())
            self.assertFalse(self.page.move_down.isEnabled())
            self.page.move_up.click()
            self.assertEqual(self.page.run_ids(),['c'])
            self.assertEqual([table.item(i,0).text() for i in range(3)],['▶','1','2'])
            self.assertEqual([table.item(i,0).data(Qt.UserRole) for i in range(3)],list('acb'))
            self.assertEqual(queue.head(queue.rows(self.catalog))['id'],'a')
            self.assertEqual(self.catalog.run_params('c')['input'],dict(sha256='keep'))
            with self.assertRaises(ValueError):
                queue.move(self.catalog,'c',1,['b','c'])
            with self.assertRaises(ValueError):
                queue.move(self.catalog,'a',1,['c','b'])
            self.page.move_down.click()
            self.page.refresh()
            self.assertEqual(self.page._waiting[queue.SOLVER],list('bc'))
            self.catalog.execute("UPDATE runs SET status='COMPLETED' WHERE id='a'")
            self.assertEqual(queue.head(queue.rows(self.catalog))['id'],'b')

    def test_series_waits_for_success_and_rolls_back_on_invalid_input(self):
        from frreact_desktop.core import rm_ht_queue as queue
        for key in "abc":
            self.catalog.execute("UPDATE runs SET status='PAUSED', solver=?,identity_hash=?,params_json=? WHERE id=?",
                (queue.SOLVER,key,json.dumps(dict(dispatch=dict(priority=0))),key))
            (self.root/key).mkdir()
            (self.root/key/'pause-after-commit').write_text('saved')
        with patch.object(queue,'ROOT',self.root),patch.object(queue,'registered'),patch.object(queue,'wake') as wake, \
             patch.object(queue.gem_queue,'global_pause',return_value=self.root/'global'), \
             patch('geochemistry.v250.rm_ht_plan.verify') as verify:
            verify.side_effect=[True, ValueError('bad input')]
            with self.assertRaises(ValueError):
                queue.resume_series(self.catalog,list('bac'),require_success=True)
            self.assertTrue(all(r['status']=='PAUSED' for r in queue.rows(self.catalog)))
            self.assertTrue(all((self.root/key/'pause-after-commit').exists() for key in 'abc'))
            wake.assert_not_called()
            verify.side_effect=None
            queue.resume_series(self.catalog,list('bac'),require_success=True)
            wake.assert_called_once()
            self.assertEqual(queue.head(queue.rows(self.catalog))['id'],'b')
            with self.assertRaises(ValueError):
                queue.move(self.catalog,'a',-1,list('bac'))
            self.catalog.execute("UPDATE runs SET status='RUNNING' WHERE id='b'")
            queue.move(self.catalog,'c',-1,list('ac'))
            self.assertEqual([r['id'] for r in queue.rows(self.catalog)],list('bca'))
            for status in ('FAILED','PAUSED'):
                self.catalog.execute("UPDATE runs SET status=? WHERE id='b'",(status,))
                self.assertIsNone(queue.head(queue.rows(self.catalog)))
            self.catalog.execute("UPDATE runs SET status='QUEUED' WHERE id='b'")
            self.assertEqual(queue.head(queue.rows(self.catalog))['id'],'b')
            self.catalog.execute("UPDATE runs SET status='COMPLETED' WHERE id='b'")
            self.assertEqual(queue.head(queue.rows(self.catalog))['id'],'c')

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
            self.addCleanup(dialog.deleteLater)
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
