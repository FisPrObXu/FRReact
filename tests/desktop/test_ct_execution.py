"""Exercise the queue state machine without starting MPI or touching the live slot."""
import fcntl
from io import BytesIO
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from frreact_desktop.core import ct_dispatch
from frreact_desktop.core.geo_request import encode, store, digest
from frreact_desktop.tools import ct_execution as ct


class NativeWarnings(unittest.TestCase):
    def test_only_intact_warnings_are_counted(self):
        head = b'WARNING: Element Ti is contained in Rutile (which has 0.0 mass),\t\n'
        warning = head+b'but is not in solution or other phases.\n'
        retries = b'WARNING: Maximum iterations exceeded, 200\n\n'
        error = b'ERROR: repeated native failure\n'
        mixed = b'WARNING: Maximum iterations exceeded, 200ERROR: rank 5\n'
        log = BytesIO()
        ct._relay_phreeqc(BytesIO(warning*10000+retries*8000+error*2+mixed*2+head),log)
        text = log.getvalue()
        self.assertTrue(text.startswith(warning+retries))
        self.assertIn(b'x 10000 including first occurrence: '+warning,text)
        self.assertIn(b'x 8000 including first occurrence: '+retries.rstrip()+b'\n',text)
        self.assertTrue(text.endswith(error*2+mixed*2+head))
        self.assertLess(len(text),1024)

    def test_untouched_unknowns_and_truncated_pair(self):
        raw = (b'WARNING: Element Al is contained in Albite(low) (which has 0.0 mass),\t\n'
               b'unknown mixed line\nWARNING: new exception\xff\n')*3+b'WARNING: Maximum iterations exceeded, 100'
        log = BytesIO()
        ct._relay_phreeqc(BytesIO(raw),log)
        self.assertEqual(log.getvalue(),raw)


class NativeExperiment(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        blob = encode({"demo": 1})
        self.key = digest(blob)
        var = patch.object(ct, "VAR_DIR", self.base)
        var.start()
        self.addCleanup(var.stop)
        self.root = ct.folder(self.key)
        store(self.root/(self.key+".json"), blob)
        self.request = dict(model_revision_id="r", project_id="p", sample_id="s", identity="id",
                            resources=dict(mpi_ranks=30, component_groups=5, requested_cores=30))
        binding = encode(dict(self.request, task_id="ct-"+self.key, input_sha256=self.key))
        store(self.root/"binding.json", binding)
        self.dispatch = dict(key=self.key, task="ct-"+self.key, sample="s", binding_sha256=digest(binding))

    def test_frozen_identity_and_duplicate_submission(self):
        req = dict(self.request, input=dict(sha256=self.key))
        self.assertEqual(ct_dispatch.check(self.dispatch, req), self.root)
        for k in ("model_revision_id", "project_id", "sample_id", "resources", "identity"):
            with self.assertRaises(ValueError):
                ct_dispatch.check(self.dispatch, dict(req, **{k: "changed"}))
        with patch.object(ct_dispatch.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as launcher:
            self.assertTrue(ct_dispatch.launch(self.dispatch))
            self.assertTrue(ct_dispatch.launch(self.dispatch))
            launcher.assert_called_once()
            self.assertEqual(ct_dispatch.status(self.dispatch)["state"], "等待准备服务")

    def test_pause_during_wait(self):
        lock, pause = self.base/"guard", self.root/"pause-after-commit"
        with lock.open("ab") as owner, lock.open("ab") as waiter:
            fcntl.flock(owner, fcntl.LOCK_EX)
            with patch.object(ct, "sleep", side_effect=lambda _: pause.touch()) as wait:
                self.assertFalse(ct.acquire(waiter, pause, self.base/"global"))
                wait.assert_called_once()
            self.assertFalse((self.base/"global").exists())
            with self.assertRaises(BlockingIOError):
                fcntl.flock(waiter, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_missing_head(self):
        store(self.root/"status.json", encode(dict(state="全历史完成", accepted_clock_s=86400)))
        with self.assertRaisesRegex(ValueError, "HEAD"):
            ct_dispatch.status(self.dispatch)

    def test_finished_publication_and_cache_repair(self):
        import numpy as np
        from frreact_core.geochemistry.v250.runtime_checkpoint import RollingStore, json_bytes
        from frreact_desktop import paths
        from frreact_desktop.core.analysis import reader_for
        from frreact_desktop.core.catalog import Catalog
        from frreact_desktop.core.object_model import Run
        cat = Catalog(self.base/"test.sqlite")
        self.addCleanup(cat.close)
        initial, work = self.root/"initial", self.root/"run"
        model = dict(components=["Ca"], phases=["Quartz"], classes=["1"],
                     database_sha256="d"*64, ct_mask_sha256="a"*64)
        grid = dict(factor=1, native_coordinates=dict(origin=[0]*3, spacing=[1]*3,
                                                      direction=np.eye(3).tolist()))
        shape = (2,3,4)
        package = dict(path=initial/"package", sha="e"*64, grid=grid, bulk=np.ones(shape),
                       model=model, database_sha256=model["database_sha256"])
        def commit(target, clock, metadata):
            cells = [dict(cell=i, pressure_Pa=clock+i, class_pore_m3=[.4],
                          class_stock_mol=[[clock+i]], mobile=[1,1,[1]]) for i in range(24)]
            store = RollingStore(target)
            store.commit(shape=shape, clock_s=clock, metadata=metadata, cells=cells, artifacts={})
            return json.loads(store.head.read_bytes())[0]
        a0 = commit(initial/"package/states", 0, dict(model=model))
        parent = dict(clock_s=0, checkpoint=a0["id"], checkpoint_sha256=a0["sha256"])
        store(initial/"a0.json", encode(dict(parent, input_file_sha256=self.key,
              package_sha256=package["sha"], database_sha256=model["database_sha256"])))
        plan = dict(parent=parent, package=str(package["path"]), package_sha256=package["sha"],
                    task_id=self.dispatch["task"], schedule=[dict(fluid="G",start_s=0,end_s=86400)])
        store(work/"adaptive-plan.json", encode(plan))
        meta = dict(model=dict(model,adaptive_plan_sha256=digest(json_bytes(plan))), fluid="G")
        ref = commit(work/"checkpoints", 86400, meta)
        milestone = work/"milestones"
        point = work/"checkpoints"/ref["id"]
        for path in point.iterdir():
            if path.is_file():
                store(milestone/"states"/ref["id"]/path.name,path.read_bytes())
        marker = dict(stage=1, fluid="G", elapsed_s=86400, checkpoint=ref["id"], checkpoint_sha256=ref["sha256"])
        path = milestone/"stage-1.json"
        store(path,encode(marker))
        cold = milestone/"stage-1-reopened-native.json"
        blob = encode(dict(clock_s=86400, checkpoint=ref["id"], communicator_size=30,
                           logical_shards=30, identical_rank_files=60))
        store(cold,blob)
        proof = dict(marker,path=str(path),marker_sha256=digest(encode(marker)),cold_sha256=digest(blob))
        store(milestone/"verified-1.json",encode(proof))
        job = dict(state="全历史完成",recovery_head=ref,accepted_clock_s=86400,endpoints=[proof])
        store(self.root/"status.json",encode(job))
        request = dict(self.request,**self.request["resources"])
        params = dict(request=request,input=dict(sha256=self.key),dispatch=dict(self.dispatch,route="experiment"))
        cat.upsert_run(Run(id="run",name="test",identity_hash="id",project_id="p",sample_id="s",
                           model_revision_id="r",database_sha256=model["database_sha256"],params=params))
        with patch.object(paths,"CACHE_DIR",self.base/"cache"), patch(
                "frreact_desktop.core.accepted_fields.verified_package",return_value=package), patch.object(
                ct_dispatch.subprocess,"run") as launch:
            ct_dispatch.refresh(cat)
            self.assertEqual(cat.get_run("run")["error"],"")
            self.assertEqual(cat.get_run("run")["status"],"COMPLETED")
            end, start = cat.field_sets("run")
            self.assertEqual([end["time_s"],start["time_s"]],[86400,0])
            field = Path(end["path"])
            field.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"校验失败"):
                reader_for(cat,end["id"])
            Path(start["path"]).unlink()
            ct_dispatch.refresh(cat)
            for item in [start,end]:
                data = reader_for(cat,item["id"]).raw("mineral_Quartz_stock_mol")
                self.assertEqual(data[3,2,1],item["time_s"]+23)
            store(cold,encode(dict(json.loads(blob),identical_rank_files=59)))
            ct_dispatch.refresh(cat)
            self.assertIn("冷读回",cat.get_run("run")["error"])
            store(cold,blob)
            ct_dispatch.refresh(cat)
            self.assertFalse(cat.get_run("run")["error"])
            store(self.root/"status.json",encode(dict(job,endpoints=[])))
            with self.assertRaisesRegex(ValueError,"已发布阶段"):
                ct_dispatch.status(self.dispatch)
            bad = encode(dict(json.loads(blob),logical_shards=29,communicator_size=29,identical_rank_files=58))
            store(cold,bad)
            wrong_ranks = dict(proof,cold_sha256=digest(bad))
            store(milestone/"verified-1.json",encode(wrong_ranks))
            store(self.root/"status.json",encode(dict(job,endpoints=[wrong_ranks])))
            with self.assertRaisesRegex(ValueError,"冷读回"):
                ct_dispatch.status(self.dispatch)
            store(work/"checkpoints/HEAD.json",encode([]))
            with self.assertRaisesRegex(ValueError,"HEAD"):
                ct_dispatch.status(self.dispatch)
            self.assertEqual(len(cat.field_sets("run")),2)
            self.assertEqual(digest((point/"manifest.json").read_bytes()),ref["sha256"])
            launch.assert_not_called()

    def running(self, stage=1):
        lock = (self.root/"service.lock").open("ab")
        self.addCleanup(lock.close)
        fcntl.flock(lock, fcntl.LOCK_EX)
        work = self.root/"run"
        windows = [dict(fluid=f, start_s=i*172800, end_s=(i+1)*172800)
                   for i, f in enumerate(("G", "W"))]
        plan = dict(task_id=self.dispatch["task"], schedule=windows,
                    clock=dict(minimum_s=86400, maximum_s=15778800))
        store(work/"adaptive-plan.json", encode(plan))
        start = windows[stage-1]["start_s"]
        store(self.root/"status.json", encode(dict(state="正式运行", stage=stage,
              fluid=windows[stage-1]["fluid"], accepted_clock_s=start)))
        trial = dict(state="attempting", accepted_clock_s=start, attempted_end_s=start+86400,
                     stage=stage-1, dt_s=86400)
        store(work/"progress.json", encode(trial))
        return work, plan, trial

    def test_first_trial_and_stale_progress(self):
        work, _, trial = self.running()
        def live():
            return ct_dispatch.status(self.dispatch)["job"]
        self.assertEqual(live()["accepted_clock_s"], 0)
        self.assertEqual(live()["attempted_end_s"], 86400)
        os.utime(work/"progress.json", (1, 1))
        self.assertNotIn("attempted_end_s", live())
        for changes in [dict(state="accepted"), dict(stage=1), dict(accepted_clock_s=86400),
                        dict(dt_s=60, attempted_end_s=60), dict(attempted_end_s=90000),
                        dict(dt_s=259200, attempted_end_s=259200), dict(dt_s=None)]:
            with self.subTest(changes=changes):
                store(work/"progress.json", encode(dict(trial, **changes)))
                self.assertNotIn("attempted_end_s", live())
        store(work/"progress.json", encode(trial))
        (self.root/"pause-after-commit").touch()
        self.assertNotIn("attempted_end_s", live())
        store(self.root/"status.json", encode(dict(state="维护暂停", attempted_end_s=86400)))
        self.assertNotIn("attempted_end_s", live())

    def test_switch_preserves_accepted_fluid(self):
        from frreact_core.geochemistry.v250.runtime_checkpoint import SCHEMA, json_bytes
        work, plan, _ = self.running(stage=2)
        folder = work/"checkpoints"/("b"*32)
        name = "cells-000000000.jsonl.gz"
        store(folder/name, b"fixture")
        meta = dict(fluid="G", model=dict(adaptive_plan_sha256=digest(json_bytes(plan))))
        manifest = encode(dict(schema=SCHEMA, id=folder.name, clock_s=172800, metadata=meta,
                     shape_zyx=[1,1,1], blocks=[dict(first=0, stop=1, name=name, sha256=digest(b"fixture"))]))
        store(folder/"manifest.json", manifest)
        ref = dict(id=folder.name, sha256=digest(manifest))
        store(folder.parent/"HEAD.json", encode([ref]))
        job = json.loads((self.root/"status.json").read_bytes())
        store(self.root/"status.json", encode(dict(job, recovery_head=ref)))
        (work/"progress.json").touch()
        current = ct_dispatch.status(self.dispatch)["job"]
        self.assertEqual((current["accepted_fluid"], current["fluid"]), ("G", "W"))
        self.assertEqual((current["accepted_clock_s"], current["attempted_end_s"]), (172800, 259200))
        self.assertEqual((current["accepted_stage"],current["attempted_stage"],current["next_stage"]),(1,2,2))
        self.assertTrue(current["service_active"])
        store(work/"progress.json",encode(dict(state="accepted")))
        boundary = ct_dispatch.status(self.dispatch)["job"]
        self.assertEqual((boundary["accepted_stage"],boundary["next_stage"]),(1,2))
        self.assertNotIn("attempted_stage",boundary)
        store(work/"adaptive-plan.json", encode(dict(plan, task_id="another")))
        with self.assertRaisesRegex(ValueError, "计划"):
            ct_dispatch.status(self.dispatch)

    def test_standalone_queue_shows_first_trial(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QLabel, QTableWidget
        from frreact_desktop.ui import compute_manager as manager
        app = QApplication.instance() or QApplication([])
        page = SimpleNamespace(schedule=QTableWidget(0,8), scheduler_label=QLabel())
        page.schedule.setProperty("dataColumns", [1, 3])
        page.schedule_created_column = manager.add_created_column(page.schedule, 3)
        page.context = SimpleNamespace(catalog=SimpleNamespace(
            query=lambda sql, ids: [(rid, "2026-12-24T02:30:00+00:00") for rid in ids]))
        self.running()
        stages = [dict(fluid=f, duration_s=172800) for f in ("G", "W")]
        params = dict(request=dict(self.request["resources"], stages=stages),
                      dispatch=dict(self.dispatch, route="experiment"))
        submission = dict(id="run", title="test", params_json=json.dumps(params))
        with patch.object(manager, "frreact_source_root", return_value=self.base):
            manager.ComputeManagerPage._show_schedule(page, submissions=[submission])
        self.assertEqual(page.schedule.rowCount(), 1)
        self.assertNotEqual(page.schedule.item(0,page.schedule_created_column).text(), "—")
        self.assertEqual([page.schedule.item(0,i).text() for i in range(1,7)],
                         ["test", "正式运行", "G", "0 天", "1 天", "4 天"])

    def test_resume_at_boundary_and_verify_completed_without_mpi(self):
        plan = dict(schedule=[dict(fluid=f, start_s=i*86400, end_s=(i+1)*86400)
                              for i,f in enumerate(["W","G"])])
        modules = {"transport_runtime.ct_worker":SimpleNamespace(plan_for=lambda *args: (None,None,plan)),
                       "transport_runtime.slot":SimpleNamespace(PAUSE=self.base/"global")}
        file = self.root/"status.json"
        pause = self.root/"pause-after-commit"
        state = dict(accepted_clock_s=0, endpoints=[])
        store(file, encode(state))
        seq = []
        def report(label, **values):
            state.update(values, state=label)
            store(file, encode(state))
        clock = 0
        def current(*args):
            return clock, {"id":str(clock)} if clock else None
        def launch(root, binding, action, stage):
            nonlocal clock
            seq.append((action,stage))
            if action == "advance":
                clock = stage*86400
                return dict(end_clock_s=clock)
            if stage == 1:
                pause.touch()
            return dict(verified_checkpoint=str(clock))
        def endpoint(work, stage, window, binding):
            return dict(stage=stage,checkpoint=str(window["end_s"]))
        with patch.dict(sys.modules, modules), patch.multiple(ct, launch_stage=launch,
                current=current, endpoint=endpoint):
            args = self.root, {}, {}, {}, report
            ct.advance(*args)
            self.assertEqual(state["state"], "维护暂停")
            self.assertEqual(state["accepted_clock_s"], 86400)
            pause.unlink()
            ct.advance(*args)
            self.assertEqual(state["state"], "全历史完成")
            ct.advance(*args, completed=True)
            self.assertEqual(seq, [("advance",1),("verify",1),("advance",2),("verify",2)])
            clock = 86400
            with self.assertRaisesRegex(ValueError, "禁止回退"):
                ct.advance(*args, completed=True)
            clock = 172800
            (self.root/"run/milestones/verified-1.json").unlink()
            with self.assertRaisesRegex(ValueError, "端点"):
                ct.advance(*args, completed=True)
            self.assertEqual(len(seq),4)
