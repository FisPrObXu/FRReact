"""Catalog and scheduler controls. No executable scheduler or production writes."""
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from frreact_desktop.core import native_control as control
from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.object_model import Project, Run
from frreact_core import completion_status as status


class NativeControlTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=root=Path(temp.name)
        self.cat=cat=Catalog(root/'test.sqlite')
        self.addCleanup(cat.close)
        self.queue=root/'queue.json'
        self.enterContext(patch.multiple(control,QUEUE=self.queue,STUDY=root))
        self.wake=self.enterContext(patch.object(control,'_wake'))
        self.key=key='geo-'+'1'*16
        self.project=Project('project','name','old')
        cat.upsert_project(self.project)
        file=root/'input.json'
        file.write_text('{}')
        digest=sha256(file.read_bytes()).hexdigest()
        origin=dict(run_id='run',project_id='project',model_revision_id='rev',identity='id',input_sha256=digest)
        reg=dict(task=dict(id=key,kind='geohistory',sample='S',target_s=172800),record=dict(desktop_origin=origin),
                 a0=dict(checkpoint='A0'),study_sha256='contract')
        (root/'registrations.json').write_text(json.dumps([reg]))
        identity=sha256(json.dumps(reg,sort_keys=True).encode()).hexdigest()
        self.entry=dict(state='RUNNING',target_s=172800,registration_sha256=identity)
        self.q=dict(active=key,contract_sha256='contract',order=[],geology_order=[key],cases={key:self.entry})
        self.save()
        cat.upsert_run(Run('run',key,project_id='project',model_revision_id='rev',identity_hash='id',
            status='RUNNING',params=dict(input=dict(path=str(file),sha256=digest),
            dispatch=dict(task=key,sample='S',kind='native-ct'))))
        self.snap=self.enterContext(patch.object(status,'snapshot',return_value={'queue':{
            key:dict(recovery_head={'id':'point'},accepted_clock_s=86400,state='PAUSED')}}))

    def save(self):
        self.queue.write_text(json.dumps(self.q))

    def act(self,action):
        control.control(self.cat,'run',action)

    def paused(self):
        self.act('pause')
        self.act('pause')
        self.assertEqual(control.inspect(self.cat,'run')[1],())
        self.assertRaises(ValueError,self.act,'cancel')
        self.entry.update(state='PAUSED',reason=control._flag().read_text())
        self.save()
        self.assertEqual(control.inspect(self.cat,'run')[1],('resume','cancel'))

    def test_resume_keeps_existing_parent(self):
        self.paused()
        self.act('resume')
        q=json.loads(self.queue.read_bytes())
        self.assertEqual(q['active'],self.key)
        self.assertEqual(q['cases'][self.key]['state'],'RESUMABLE')
        self.assertEqual(q['cases'][self.key]['user_actions'][0]['checkpoint'],'point')
        self.wake.assert_called_once()
        self.assertFalse(control._flag().exists())

    def test_cancel_retains_evidence_and_is_idempotent(self):
        self.paused()
        with control._lock('supervisor.lock'):
            self.assertRaises(ValueError,self.act,'cancel')
        self.act('cancel')
        self.act('cancel')
        q=json.loads(self.queue.read_bytes())
        self.assertIsNone(q['active'])
        self.assertEqual(q['cases'][self.key]['state'],'CANCELLED')
        self.assertEqual(len(q['cases'][self.key]['user_actions']),1)
        self.assertEqual(self.cat.list_runs(),[])
        self.assertTrue(self.cat.get_run('run'))
        self.assertTrue((self.root/'input.json').is_file())
        self.wake.assert_not_called()

    def test_no_wrong_owner_or_changed_input(self):
        control._flag().write_text('maintenance')
        self.assertRaises(FileExistsError,self.act,'pause')
        self.assertRaises(ValueError,self.act,'cancel')
        self.assertEqual(control._flag().read_text(),'maintenance')
        control._flag().unlink()
        (self.root/'input.json').write_text('changed')
        self.assertRaises(ValueError,self.act,'pause')
        self.assertFalse(control._flag().exists())

    def test_local_title_survives_refresh(self):
        self.cat.rename_project('project','新名称')
        self.cat.upsert_project(self.project)
        self.assertEqual(self.cat.get_project('project')['title'],'新名称')
        self.assertEqual(self.cat.get_project('project')['name'],'name')
        self.cat.upsert_project(Project('second','second','其他'))
        for bad in (' ', '其他','a\nb'):
            self.assertRaises(ValueError,self.cat.rename_project,'project',bad)
        self.assertEqual(self.cat.get_project('project')['title'],'新名称')
