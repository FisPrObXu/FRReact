"""Restart simulation with a private catalog row, CT root, user bus stub and genuine flock."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from frreact_desktop.core import ct_dispatch
from frreact_desktop.tools import ct_execution, reconcile_ct as reconcile
from frreact_desktop.core.geo_request import encode, digest, store


class Reconcile(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.q = self.base/'control/queue.json'
        for context in (patch.multiple(reconcile, ROOT=self.base, STUDY=self.base, QUEUE=self.q),
                        patch.object(ct_execution,'VAR_DIR',self.base/'var')):
            context.start()
            self.addCleanup(context.stop)
        self.queue = dict(policy='run_to_target', cases={})
        store(self.q, encode(self.queue))
        store(self.base/'registrations.json', encode([]))
        blob = encode({'demo':1})
        key = digest(blob)
        self.root = ct_execution.folder(key)
        store(self.root/(key+'.json'), blob)
        request = dict(identity='identity', resources=dict(mpi_ranks=30),
                       model_revision_id='r',project_id='p',sample_id='s')
        binding = dict(request, task_id='ct-'+key, input_sha256=key)
        store(self.root/'binding.json',encode(binding))
        self.dispatch = dict(task='ct-'+key, key=key, sample='s', binding_sha256=digest(encode(binding)))
        self.row = dict(id='run_fixture',identity_hash='identity',model_revision_id='r',project_id='p',
                        sample_id='s',accepted_s=0,status='QUEUED',error='',
                        params_json=json.dumps(dict(dispatch=self.dispatch)))
        store(self.root.parents[1]/'run_fixture.json', encode(dict(request,run_id='run_fixture',input=dict(sha256=key))))
        self.job = dict(state='等待计算槽', task='ct-'+key, input_sha256=key, accepted_clock_s=0)
        store(self.root/'status.json',encode(self.job))

    def test_restart_duplicate_wakeups(self):
        before=(self.root/'binding.json').read_bytes()
        with patch.object(reconcile,'manager_idle',return_value=True), patch.object(
                ct_dispatch.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as start:
            self.assertEqual(reconcile.reconcile(self.row)['decision'],'可接续')
            start.assert_not_called()
            with ThreadPoolExecutor(4) as pool:
                results=list(pool.map(lambda _:reconcile.reconcile(self.row,True)['decision'],range(8)))
            self.assertEqual(results.count('已请求接续'),1)
            self.assertEqual(start.call_count,1)
            self.assertEqual(start.call_args.args[0][-2:],
                             ['execute',str(self.root/(self.root.name+'.json'))])
            self.assertEqual((self.root/'binding.json').read_bytes(),before)

    def test_pause_fault_and_lock_ownership(self):
        with patch.object(reconcile,'manager_idle',return_value=True), patch.object(
                ct_dispatch.subprocess,'run') as start:
            for flag in (self.root/'pause-after-commit', self.q.parent/'pause-after-commit'):
                flag.write_text('maintenance')
                self.assertEqual(reconcile.reconcile(self.row,True)['decision'],'已请求暂停')
                self.assertEqual(flag.read_text(),'maintenance')
                flag.unlink()
            for lock in (self.q.parent/'supervisor.lock',self.root/'service.lock',
                         self.base/'research/projects/v250_native_compute.lock'):
                lock.parent.mkdir(exist_ok=True,parents=True)
                with lock.open('ab') as fd:
                    fcntl.flock(fd,fcntl.LOCK_EX)
                    reconcile.reconcile(self.row,True)
                    with lock.open('rb') as other, self.assertRaises(BlockingIOError):
                        fcntl.flock(other,fcntl.LOCK_SH|fcntl.LOCK_NB)
            for field in (dict(shared_fault='fault'),dict(active='other')):
                store(self.q,encode(self.queue|field))
                reconcile.reconcile(self.row,True)
            store(self.q,encode(self.queue))
            for state in ('维护暂停','故障暂停','提交失败'):
                store(self.root/'status.json',encode(dict(self.job,state=state)))
                self.assertEqual(reconcile.reconcile(self.row,True)['decision'],state)
            with patch.object(ct_dispatch,'status',return_value=dict(state='全历史完成')):
                self.assertEqual(reconcile.reconcile(self.row,True)['decision'],'全历史完成')
            start.assert_not_called()

    def test_manager_unavailable_and_missing_parent(self):
        with patch.object(ct_dispatch.subprocess,'run',return_value=SimpleNamespace(returncode=1,stdout='')) as proc:
            self.assertEqual(reconcile.reconcile(self.row,True)['decision'],'用户服务未确认空闲')
            self.assertEqual(proc.call_args.args[0][0],'systemctl')
            proc.reset_mock()
            store(self.root/'status.json',encode(dict(self.job,state='正式运行')))
            self.assertEqual(reconcile.reconcile(self.row,True)['decision'],'缺少原生恢复证据')
            store(self.root/'status.json',encode(dict(self.job,accepted_clock_s=86400)))
            with self.assertRaisesRegex(ValueError,'HEAD'):
                reconcile.reconcile(self.row,True)
            proc.assert_not_called()
