"""Qt request → native preparation, with a disposable catalog and no MPI service."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from frreact_desktop.core import experiment_queue as queue, geo_request as geo, pending
from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.object_model import Project, Run
from frreact_desktop.tools import native_input


class ExperimentQueue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from frreact_desktop.ui.context import AppContext
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = self.root = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.multiple(geo, INTAKE=root/"intake", VAR_DIR=root, RUNTIME_HOME=root))
        stack.enter_context(patch("frreact_desktop.paths.PROJECTS_DIR", root/"projects"))
        self.launch = stack.enter_context(patch.object(geo, "_launch"))
        cat = self.cat = Catalog(root/"local.db")
        stack.callback(cat.close)
        cat.upsert_project(Project(id="p", name="experiment"))
        ctx = self.ctx = AppContext(cat)
        ctx.compute.request_dir = root
        ctx.production.outbox_dir = root/"outbox"
        ctx.production.campaign_roots = []
        ctx.production.probe.budget = lambda: SimpleNamespace(
            campaign_active=True, cores_total=40, available_for_mpi=10)
        resources = dict(mpi_ranks=30, component_groups=5, requested_cores=30)
        spec = dict(authoring_mode="ct-conditioned", ct_source={"roi_id":"R"}, materials=[], minerals=[], stages=[dict(fluid=s) for s in
                    ("G_S010", "W_Ron11_background", "N_S140")])
        saved = dict(identity="test", project_id="p", model_revision_id="rev",
                     database_sha256="db", resources=resources, model=spec)
        ref = dict(path=str(root/"archived.json"), sha256=geo.digest(geo.encode(saved)))
        geo.store(Path(ref["path"]), geo.encode(saved))
        req = dict(spec=spec, title="CT test", **resources)
        cat.upsert_run(Run(id="a", name="a", title=req["title"], project_id="p", kind="candidate",
            status="QUEUED", database_sha256="db", identity_hash="test", model_revision_id="rev",
            params=dict(input=ref, request=req, preflight_report=[dict(status="ok")])))
        request = dict(run_id="a", identity="test", model_revision_id="rev", project_id="p",
                       input=ref, title=req["title"])
        geo.store(root/"a.json", geo.encode(request))
        self.source = dict(ct_source=dict(archive_sha256="ct", roi_id="roi", sample_id="donor"))
        self.base = self.put(dict(spec=self.source))
        self.record = dict(schema=native_input.SCHEMA, provenance=self.base, request=request,
                           record=dict(sample="sample"))
        task = "geo-" + hashlib.sha256(json.dumps("sample").encode()).hexdigest()[:16]
        self.preview = dict(key=self.put(self.record), task=task, sample="sample", rows=3, stage="G")

    def put(self, value):
        blob = geo.encode(value)
        key = geo.digest(blob)
        geo.store(queue.receipt(key), blob)
        return key

    def test_wait_instead_of_second_ticket(self):
        from PySide6.QtWidgets import QMessageBox
        from frreact_desktop.ui.compute_manager import ComputeManagerPage
        state = dict(campaign_role="verification_geohistory", running_tasks=1, configured_ranks=30,
                     updated_at="2026-12-14", jobs=[], geology=[dict(id="sample", state="WAIT_INPUT")])
        geo.store(self.root/"var/run/ct/active-jobs.json", geo.encode(state))
        with patch("frreact_desktop.ui.compute_manager.frreact_source_root", return_value=self.root), \
                patch("frreact_desktop.ui.queue_dialog.preview", return_value=self.preview), \
                patch.object(geo, "command", return_value=["mock"]), \
                patch.object(QMessageBox, "question", side_effect=[QMessageBox.No, QMessageBox.Yes]), \
                patch.object(QMessageBox, "warning") as warning:
            page = ComputeManagerPage(self.ctx)
            self.addCleanup(page.close)
            page.select_runs(["a"])
            self.assertEqual(page.ticket_button.text(), "加入计算队列")
            self.assertTrue(self.ctx.production.can_dispatch("a").waiting)
            page.ticket_button.click()
            self.launch.assert_not_called()
            self.assertNotIn("dispatch", self.cat.run_params("a"))
            page.ticket_button.click()
            warning.assert_not_called()
            self.launch.assert_called_once()
            self.assertEqual(page.schedule.item(0,1).text(), "CT test")
            self.assertEqual(page.schedule.item(0,2).text(), "等待准备服务")
            self.assertNotEqual(page.schedule.item(0,page.schedule_created_column).text(), "—")
            self.assertFalse(page.ticket_button.isEnabled())
            self.assertFalse(self.ctx.production.create_ticket("a").allowed)
            self.assertFalse(self.ctx.compute.transition("a", "ARCHIVED"))
            with self.assertRaises(ValueError):
                pending.update(self.ctx, "a", withdraw=True)
            with self.assertRaises(ValueError):
                geo.submit(self.source, queue.receipt(self.base))
            job = dict(sample="sample", execution="运行中", accepted_clock_s=31557600)
            state["queue"] = {self.preview["task"]: job}
            geo.store(self.root/"var/run/ct/active-jobs.json", geo.encode(state))
            geo.store(queue.receipt(self.preview["key"]).parent/"status.json",geo.encode(dict(state="已提交正式队列")))
            page.refresh()
            self.assertIn("已接受 1 年", page.detail.toPlainText())

    def test_revision_identity_after_cancellation(self):
        previous = queue.receipt(self.preview["key"])
        geo.submit(self.source, previous)
        status = previous.parent/"status.json"
        geo.store(status, geo.encode(dict(state="已撤销")))
        with self.assertRaises(ValueError):
            geo.submit(self.source, previous)
        revised = dict(self.record, task_scope="input-v1")
        key = self.put(revised)
        preview = dict(self.preview, key=key)
        with self.assertRaises(ValueError):
            queue.confirm(self.ctx, "a", preview)
        signature = json.dumps(["sample",revised["request"]["input"]["sha256"]]).encode()
        preview["task"] = "geo-"+hashlib.sha256(signature).hexdigest()[:16]
        self.assertTrue(queue.confirm(self.ctx, "a", preview))
        self.assertEqual(self.launch.call_count, 2)
        self.assertEqual(json.loads(status.read_bytes()),dict(state="已撤销"))
        self.assertEqual(self.cat.run_params("a")["dispatch"]["task"],preview["task"])

    def test_launch_failure_and_retry(self):
        self.launch.side_effect = OSError("offline")
        with self.assertRaises(OSError):
            queue.confirm(self.ctx, "a", self.preview)
        self.assertNotIn("dispatch", self.cat.run_params("a"))
        self.assertFalse(geo.last_status(self.source))
        self.launch.side_effect = None
        queue.confirm(self.ctx, "a", self.preview)
        dispatch = self.cat.run_params("a")["dispatch"]
        with self.assertRaises(ValueError):
            queue.confirm(self.ctx, "a", dispatch)
        path = queue.receipt(dispatch["key"]).parent/"status.json"
        geo.store(path, geo.encode(dict(state="提交失败", error="cold")))
        self.assertTrue(queue.confirm(self.ctx, "a", dispatch))
        self.assertEqual(self.launch.call_count, 3)

    def test_interrupted_service_keeps_input_and_receipt(self):
        import fcntl
        queue.confirm(self.ctx, "a", self.preview)
        ref = self.cat.run_params("a")["dispatch"]
        folder = queue.receipt(ref["key"]).parent
        with (folder / "service.lock").open("a+b") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            geo.store(folder / "status.json", geo.encode(dict(state="等待前序任务完成", guarded=True)))
            self.assertEqual(queue.status(ref)["state"], "等待前序任务完成")
        self.assertEqual(queue.status(ref)["state"], "提交失败")
        self.assertTrue(queue.confirm(self.ctx, "a", ref))
        self.assertEqual(queue.verified(ref["key"]), self.record)
        self.assertTrue(list(folder.glob("previous-status-*.json")))

    def test_read_after_confirmation(self):
        with self.assertRaises(ValueError):
            queue.confirm(self.ctx, "a", dict(self.preview, sample="different"))
        changed = deepcopy(self.record)
        changed["request"]["identity"] = "modified"
        with self.assertRaises(ValueError):
            queue.confirm(self.ctx, "a", dict(self.preview,key=self.put(changed)))
        queue.receipt(self.preview["key"]).write_bytes(b"{}")
        with self.assertRaises(ValueError):
            queue.confirm(self.ctx, "a", self.preview)
        self.launch.assert_not_called()

    def test_host_cannot_supply_requested_ranks(self):
        self.ctx.production.probe.budget = lambda: SimpleNamespace(
            campaign_active=True, cores_total=24, available_for_mpi=10)
        decision = self.ctx.production.can_dispatch("a")
        self.assertFalse(decision.waiting or decision.allowed)
        with self.assertRaises(ValueError):
            queue.confirm(self.ctx, "a", self.preview)
        self.launch.assert_not_called()

    def test_ct_binding(self):
        model = dict(ct_source=dict(self.source["ct_source"],sample_id="local"))
        self.assertEqual(native_input.provenance(model), self.base)
        with self.assertRaises(ValueError):
            native_input.provenance(dict(ct_source=dict(model["ct_source"],roi_id="other")))
        self.put(dict(spec=self.source,record=dict(sample="ambiguous")))
        with self.assertRaises(ValueError):
            native_input.provenance(model)

    def test_dense_class_uses_its_own_finite_inventory(self):
        basis = ["oxide", "sulfide"]
        row = dict(material={"initial_state":"retained_rock"}, solid_volume_fractions={"sulfide":1})
        cfg = dict(classes={"5":row}, chemistry=dict(mineral_order=basis),
                   class_model=dict(capacity_limited_precipitation={},precipitation={"oxide":{"2":{}}}))
        item = dict(label="9", material_kind="dense",initial_state="retained", name="dense",
                    hydraulic_domain="可达",restricted_precipitation_phases=[], throat_fraction=0,
                    solid_mineral_fractions={"oxide":0.9,"sulfide":0.1}, permeability_exponent=None,
                    porosity=0.005,permeability_m2=1e-18)
        model = dict(materials=[item],minerals=[dict(name=k,finite=True,permission="equilibrium",
                                                   molar_volume_m3_mol=1e-5) for k in basis])
        init = dict(interface_class="4",class_map={"9":"5"})
        audit = dict(phases={k:dict(native=k,molar_volume_cm3_mol=10) for k in basis})
        with patch.dict(sys.modules, {"transport_runtime.mineral_checks":SimpleNamespace(review_classes=lambda *_:audit)}):
            native_input.materials(cfg, init, model, {})
            self.assertEqual(row["solid_volume_fractions"], item["solid_mineral_fractions"])
            self.assertEqual(row["material"]["reactive_phases"], basis)
            self.assertEqual(row["material"]["volume_phases"], basis)
            self.assertIsNone(row["material"]["permeability_exponent"])
            self.assertNotIn("5", cfg["class_model"]["precipitation"]["oxide"])
            item["hydraulic_domain"] = "不可达"
            native_input.materials(cfg, init, model, {})
            self.assertFalse(row["material"]["accessible"])
            self.assertEqual(row["material"]["reactive_phases"], [])
            self.assertEqual(row["material"]["volume_phases"], [])
            self.assertEqual(row["solid_volume_fractions"], item["solid_mineral_fractions"])
            self.assertEqual((row["phi"],row["K_m2"]),(0.005,1e-18))
            model["minerals"][0]["finite"] = False
            with self.assertRaises(ValueError):
                native_input.materials(cfg, init, model, {})
