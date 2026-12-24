"""Disposable metadata only. No study, native state, service or catalog is modified."""
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from frreact_core import completion_status as status


YEAR=31557600


def write(path, value):
    path.parent.mkdir(exist_ok=True,parents=True)
    raw=json.dumps(value,sort_keys=True,ensure_ascii=False).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


class RegistrationTest(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.study=self.root/'study'
        self.file=self.root/'control/queue.json'
        self.registry=self.study/'registrations.json'
        override=patch.multiple(status,ROOT=self.root,STUDY=self.study,QUEUE=self.file)
        override.start()
        self.addCleanup(override.stop)
        contract=write(self.study/'study.json',dict(tasks={}))
        self.entries=[]
        for i in range(2):
            key=f'geo-{i:016x}'
            identity=f'initial-{i}'
            digest=write(self.root/str(i)/'states'/identity/'manifest.json',dict(
                id=identity,clock_s=0,metadata={}))
            a0=dict(package=str(i),checkpoint=identity,checkpoint_sha256=digest,database_sha256='db')
            task=dict(id=key,kind='geohistory',sample=f'fixture-{i}',mpi_ranks=30,target_s=700*YEAR,
                stages=[dict(fluid=f,duration_s=d*YEAR) for f,d in zip('GWN',(100,500,100))])
            self.entries.append(dict(study_sha256=contract,task=task,a0=a0))
        write(self.registry,self.entries)
        self.first,self.second=[r['task']['id'] for r in self.entries]
        self.q=dict(policy='run_to_target',order=[],active=None,cases={},contract_sha256=contract)
        write(self.file,self.q)

    def active(self):
        signature=sha256(json.dumps(self.entries[0],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        self.q.update(active=self.first,geology_order=[self.first])
        self.q['cases'][self.first]=dict(registration_sha256=signature,state='RUNNING',target_s=700*YEAR)
        write(self.file,self.q)
        folder=self.study/'runs'/self.first
        end=100*YEAR
        point=dict(id='commit',clock_s=end,metadata={})
        sig=write(folder/'checkpoints/commit/manifest.json',point)
        write(folder/'checkpoints/HEAD.json',[dict(id='commit',sha256=sig)])
        write(folder/'current-session.json',dict(command='advance',mpi_ranks=30))
        write(folder/'progress.json',dict(state='attempting',accepted_clock_s=end,attempted_end_s=end+86400))
        return folder

    def test_nonpreemptive_append(self):
        self.active()
        # Unacknowledged entries can reference only their own unaged state.
        write(self.study/'runs'/self.second/'checkpoints/HEAD.json',[dict(id='unrelated')])
        before=self.file.read_bytes()
        s=status.snapshot()
        self.assertEqual((s['active'],s['next'],s['order']),(self.first,self.second,[self.first,self.second]))
        self.assertEqual((s['running_tasks'],s['configured_ranks']),(1,30))
        a,b=s['geology'][:2]
        self.assertEqual((a['fluid'],a['accepted_clock_s'],a['attempted_end_s']),('W',100*YEAR,100*YEAR+86400))
        self.assertEqual((b['state'],b['order'],b['accepted_clock_s'],b['target_s']),('QUEUED',2,0,700*YEAR))
        self.assertEqual((b['recovery_head']['id'],b['active_ranks'],b['attempted_end_s']),('initial-1',0,None))
        self.assertEqual(s['pending_dispatch'],[self.second])
        self.assertEqual(len(s['geology']),status.FORMAL_SAMPLES)
        self.assertEqual(before,self.file.read_bytes())

    def test_idle_pause_and_shared_fault(self):
        self.assertEqual(status.snapshot()['next'],self.first)
        pause=self.file.parent/'pause-after-commit'
        pause.write_text('maintenance')
        self.assertEqual(status.snapshot()['state'],'PAUSED')
        self.assertIsNone(status.snapshot()['next'])
        pause.unlink()
        self.active()
        self.q.update(active=None,shared_fault=self.first)
        self.q['cases'][self.first]['state']='FAILED'
        write(self.file,self.q)
        s=status.snapshot()
        self.assertIsNone(s['next'])
        self.assertEqual(s['state'],'FAILED')
        self.assertEqual(s['geology'][0]['accepted_clock_s'],100*YEAR)
        self.assertIsNone(s['geology'][0]['attempted_end_s'])

    def test_changed_registry(self):
        self.active()
        for rows in ([],self.entries[::-1],self.entries*2,
                     [self.entries[0]|dict(altered=True)],self.entries+[self.entries[0]],
                     [self.entries[0],self.entries[1]|dict(record=dict(synthetic=True))]):
            write(self.registry,rows)
            with self.assertRaises(ValueError):
                status.snapshot()

    def test_cold_receipt_is_bound_to_publication(self):
        folder=self.active()/'milestones'
        marker=dict(stage=1,fluid='G',elapsed_s=100*YEAR,checkpoint='commit')
        write(folder/'stage-1.json',marker)
        cold=dict(checkpoint='commit',clock_s=100*YEAR,identical_rank_files=60,communicator_size=30)
        path=folder/'stage-1-reopened-native.json'
        sig=write(path,cold)
        self.assertEqual(status.snapshot()['geological_stage_count'],0)
        write(folder/'stage-1-published.json',dict(marker=marker,cold_sha256=sig))
        self.assertEqual(status.snapshot()['geological_stage_count'],1)
        write(path,cold|dict(modified=True))
        s=status.snapshot()
        self.assertEqual(s['geological_stage_count'],0)
        self.assertEqual(s['geology'][0]['accepted_clock_s'],100*YEAR)

    def test_native_queue_contributes_once_even_without_a_live_submission(self):
        import os
        from types import SimpleNamespace
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication, QLabel, QTableWidget
        from frreact_desktop.ui import compute_manager as manager
        app=QApplication.instance() or QApplication([])
        page=SimpleNamespace(schedule=QTableWidget(0,8),scheduler_label=QLabel())
        page.schedule.setProperty("dataColumns", [1, 3])
        page.schedule_created_column = manager.add_created_column(page.schedule, 3)
        page.context = SimpleNamespace(catalog=SimpleNamespace(query=lambda *args: []))
        native=dict(task='ct-'+'a'*64, id='native',sample='native',kind='ct-experiment',
                    state='RUNNING',execution='正式运行',mpi_ranks=30,endpoints=[],request_id='r',
                    accepted_clock_s=100*YEAR,attempted_end_s=101*YEAR,accepted_fluid='G',
                    attempted_fluid='W',next_fluid='W',fluid='W')
        with patch.object(status,'queued_rows',return_value=[native]):
            s=status.snapshot()
        self.assertEqual((s['active'],s['running_tasks'],s['configured_ranks']),(native['task'],1,30))
        self.assertIsNone(s['queues']['completion']['active'])
        self.assertEqual(s['queue'][s['active']],native)
        with patch.object(manager,'frreact_source_root',return_value=self.root):
            write(self.root/'var/run/ct/active-jobs.json',s)
            for submissions in ([],[dict(id='r',params_json=json.dumps(dict(dispatch=native)))]):
                manager.ComputeManagerPage._show_schedule(page,submissions=submissions)
                self.assertEqual(page.schedule.rowCount(),status.FORMAL_SAMPLES)
                self.assertIn('运行 1 项',page.scheduler_label.text())
                self.assertEqual(page.schedule.item(status.FORMAL_SAMPLES-1,1).text(),'native')
                self.assertEqual(page.schedule.item(status.FORMAL_SAMPLES-1,page.schedule_created_column).text(),'—')
                self.assertIn('已接受 G',page.schedule.item(status.FORMAL_SAMPLES-1,7).text())
        page.schedule.close()
        page.scheduler_label.close()
        app.processEvents()

    def test_manager_displays_pending_and_current_separately(self):
        from types import SimpleNamespace
        import os
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication, QLabel, QTableWidget
        from frreact_desktop.ui import compute_manager as manager
        self.active()
        app=QApplication.instance() or QApplication([])
        page=SimpleNamespace(schedule=QTableWidget(0,8),scheduler_label=QLabel())
        page.schedule.setProperty("dataColumns", [1, 3])
        page.schedule_created_column = manager.add_created_column(page.schedule, 3)
        page.context = SimpleNamespace(catalog=SimpleNamespace(query=lambda *args: []))
        with patch.object(manager,'frreact_source_root',return_value=self.root):
            write(self.root/'var/run/ct/active-jobs.json',status.snapshot())
            manager.ComputeManagerPage._show_schedule(page)
            self.assertIn('下一项 fixture-1',page.scheduler_label.text())
            self.assertIn('新登记待接收 1 项',page.scheduler_label.text())
            self.assertIn('运行 1 项    使用 30 个 MPI 进程',page.scheduler_label.text())
            self.assertEqual(page.schedule.rowCount(),status.FORMAL_SAMPLES)
            self.assertEqual(page.schedule.item(0,4).text(),'100 年')
            self.assertEqual(page.schedule.item(1,4).text(),'0 天')
            self.assertEqual(page.schedule.item(1,6).text(),'700 年')
            self.assertIn('initial-1',page.schedule.item(1,7).toolTip())
            (self.file.parent/'pause-after-commit').write_text('maintenance')
            write(self.root/'var/run/ct/active-jobs.json',status.snapshot())
            manager.ComputeManagerPage._show_schedule(page)
            self.assertIn('已请求暂停',page.scheduler_label.text())
            self.assertNotIn('下一项 fixture-1',page.scheduler_label.text())
        page.schedule.close()
        page.scheduler_label.close()
        app.processEvents()
