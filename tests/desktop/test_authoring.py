"""Exercise manual CT authoring without a campaign, named specimen or solver."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox
from frreact_desktop.core.authoring import GROUPS, copy_parameters, derive, inlet_area
from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.experiments import build_variants, request_from_variant
from frreact_desktop.core.governance import Budget
from frreact_desktop.core.model_inputs import review_model_inputs
from frreact_desktop.core.object_model import DatabaseRef, Model, ModelRevision, Project, Sample, scientific_hash
from frreact_desktop.core.production_adapter import ProductionAdapter
from frreact_desktop.core.production_consumer import ProductionConsumer
from frreact_desktop.ui.context import AppContext
from frreact_desktop.ui.experiment_designer import ExperimentDesignerPage
from frreact_desktop.ui.model_builder import ModelBuilderPage


def specimen():
    ct = dict(roi_id="same-roi", archive_sha256="a"*64, structure_status="verified",
              sample_id="specimen", field_set_id="labels", native_shape_zyx=[12, 12, 12],
              coordinate_frame={"spacing_m_xyz": [1.e-5, 2.e-5, 3.e-5]},
              class_voxel_counts={"2": 492, "8": 412, "13": 512, "21": 212, "94": 100})
    materials = []
    for label, role, state, phi in [
            ("2", "pore", "observed_void", 1.), ("8", "rock", "retained", .1),
            ("13", "rock", "retained", .1), ("21", "fill", "reopened", 1.),
            ("94", "dense", "retained", .01)]:
        materials.append(dict(label=label, name=role, material_kind=role,
            initial_state=state, porosity=phi, throat_fraction=0., permeability_m2=1.e-15,
            hydraulic_domain="可达", interpretation="hypothesis", permeability_exponent=3.,
            restricted_precipitation_phases=[],
            solid_mineral_fractions={"Quartz" if label == "8" else "Magnetite": 1.} if phi < 1. else {}))
    water = dict(unit="mol/L", composition={"Na": .12, "Cl": .12})
    spec = dict(authoring_mode="ct-conditioned", name="two rocks", ct_source=ct,
        materials=materials, boundary=dict(inlet="x-", outlet="x+", mode="discharge", inlet_flow_m3_s=1.e-13),
        minerals=[dict(name=name, permission="equilibrium", finite=True, molar_volume_m3_mol=2.e-5)
                  for name in ("Quartz", "Magnetite")], database_id="db", grid=dict(nx=4, ny=4, nz=4),
        temperature_C=90., pressure_Pa=2.e7, hydraulic_feedback="dynamic",
        fluid=dict(water, name="start"), solutions={k: dict(water, prepared_solution_sha256=k) for k in ("sea", "warm")},
        stages=[dict(fluid=name, temperature_C=90., duration_s=86400.) for name in ("sea", "warm")])
    derive(spec)
    return spec


class Authoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        from PySide6.QtCore import QCoreApplication, QEvent
        self.addCleanup(QCoreApplication.sendPostedEvents, None, QEvent.DeferredDelete)
        self.root = Path(temp.name)
        self.catalog = cat = Catalog(self.root/"catalog.sqlite")
        self.addCleanup(cat.close)
        cat.upsert_project(Project(id="p", name="SEM-2", store_path=str(self.root)))
        cat.upsert_sample(Sample(id="specimen", name="other", project_id="p"))
        cat.upsert_model(Model(id="m", name="new", project_id="p", sample_id="specimen"))
        self.spec = specimen()
        cat.upsert_revision(ModelRevision(id="v", name="r0001", model_id="m", spec=self.spec,
                                          content_hash=scientific_hash(self.spec)))
        cat.upsert_database(DatabaseRef(id="db", name="Test", sha256="a"*64, minerals=["Quartz", "Magnetite"]))
        self.ctx = AppContext(cat)
        self.ctx.set_project("p")
        self.ctx.project_service.projects_dir = self.root
        self.ctx.compute.request_dir = self.root/"requests"
        self.ctx.compute.probe.budget = lambda: Budget(4, 3, 8, 4, 0)

    def test_remap_repeated_rock_and_no_inherited_stock(self):
        src = deepcopy(self.spec)
        src["ct_source"]["sample_id"] = "donor"
        src.update(checkpoint="stale", a0={"wrong": 1}, pre_equilibrium=True)
        src["minerals"][0]["inventory_mol"] = 55
        new = copy_parameters(self.spec, src, {"13": "8", "8": "8"}, list(GROUPS), "v2")
        self.assertEqual(new["ct_source"], self.spec["ct_source"])
        self.assertFalse({"a0", "pre_equilibrium", "checkpoint"} & new.keys())
        self.assertAlmostEqual(new["minerals"][0]["inventory_mol"], (412 + 512) * 6e-15 * .9 / 2e-5, places=17)
        new["materials"][1]["solid_mineral_fractions"]["Quartz"] = .6
        derive(new)
        self.assertEqual(new["materials"][2]["solid_mineral_fractions"], {"Quartz": 1.})
        self.assertIsNone(new["minerals"][0]["inventory_mol"])
        self.assertTrue(review_model_inputs(new))
        self.assertAlmostEqual(inlet_area(new), 12 * 12 * 2e-5 * 3e-5)

    def test_reopened_caption_does_not_change_frozen_input(self):
        page = ModelBuilderPage(self.ctx, project_id="p", revision_id="v")
        self.addCleanup(page.deleteLater)
        self.addCleanup(page.close)
        original = deepcopy(self.spec)
        original["materials"][3]["name"] = "高衰减致密区"
        page._apply_spec(original)
        item = page.material_table.item(3,1)
        self.assertIn("重开充填",item.text())
        self.assertEqual(page._collect_spec()["materials"],original["materials"])
        item.setText("新名称")
        self.assertEqual(page._collect_spec()["materials"][3]["name"],"新名称")

    def test_spatial_controls_roundtrip_and_native_masks(self):
        from frreact_desktop.ui.material_rules import MaterialRules
        from frreact_desktop.core.material_rules import apply_rules, from_native
        page = ModelBuilderPage(self.ctx, project_id="p", revision_id="v")
        self.addCleanup(page.deleteLater)
        self.addCleanup(page.close)
        page.material_table.cellWidget(4, 6).setCurrentText("不可达")
        page.material_table.cellWidget(1, 11).setCurrentText("关闭")
        dialog = MaterialRules(page, page._collect_spec())
        self.addCleanup(dialog.deleteLater)
        table = dialog.tabs.widget(1)
        for j in (2, 3, 4):
            table.item(0, j).setCheckState(Qt.Checked)
        table.cellWidget(0, 5).setValue(3)
        table.cellWidget(0, 6).setText("0.25")
        dialog.accept()
        page._apply_spec(dialog.model)
        result = page._collect_spec()
        self.assertEqual(result["materials"], dialog.model["materials"])
        self.assertEqual(result["class_inventory_mol"], self.spec["class_inventory_mol"])
        mapping = {r["label"]: str(i+10) for i, r in enumerate(result["materials"])}
        cfg = dict(classes={k: dict(material={}) for k in mapping.values()},
                   chemistry=dict(mineral_order=["Quartz", "Magnetite"]),
                   class_model=dict(precipitation={}))
        apply_rules(cfg, mapping, result)
        self.assertEqual(cfg["classes"]["11"]["K_m2"], 0.)
        self.assertTrue(cfg["classes"]["11"]["material"]["accessible"])
        self.assertEqual(cfg["classes"]["14"]["K_m2"], 1.e-15)
        self.assertFalse(cfg["classes"]["14"]["material"]["accessible"])
        self.assertEqual(cfg["class_model"]["precipitation"]["Quartz"],
                         {"11": dict(priority=3, weight=.25)})
        self.assertEqual(from_native(cfg, "11"), result["materials"][1]["phase_rules"])
        copied = copy_parameters(self.spec, result, {"13": "8"}, ["fractions"], "other")
        self.assertEqual(copied["materials"][2]["phase_rules"], from_native(cfg, "11"))
        self.assertTrue(copied["materials"][2].get("flow_enabled", True))
        copied["materials"][2]["phase_rules"]["Quartz"]["site"]["weight"] = 0
        self.assertTrue(any("区 13 · Quartz" in e.message for e in review_model_inputs(copied)))

    def test_editor_independent_chemistry_and_access(self):
        page = ModelBuilderPage(self.ctx, project_id="p", revision_id="v")
        self.addCleanup(page.deleteLater)
        self.addCleanup(page.close)
        self.assertTrue(page.validate(), page.validation.text())
        page.material_table.cellWidget(4, 6).setCurrentText("不可达")
        self.assertEqual(page._collect_spec()["class_inventory_mol"]["94"], self.spec["class_inventory_mol"]["94"])
        page.mineral_table.item(0, 9).setText(".35")
        page.mineral_table.item(1, 9).setText(".65")
        result = page._collect_spec()
        self.assertEqual(result["materials"][1]["solid_mineral_fractions"], {"Quartz": .35, "Magnetite": .65})
        self.assertEqual(result["materials"][2], self.spec["materials"][2])
        self.assertEqual(result["fluid"]["unit"], "mol/L")
        self.assertTrue(page.is_dirty())
        page.save_revision()
        self.assertEqual(self.ctx.project_service.latest_revision("p")["spec"], result)
        self.assertEqual(self.ctx.project_service.model_spec("v"), self.spec)

    def test_no_history_cycling_or_scaling_solid_volume(self):
        for key, value in [("temperature", ["300"]), ("fluids", ["sea"]), ("inventory", "2")]:
            with self.assertRaises(ValueError):
                build_variants(self.spec, {key: [value]})
        v, = build_variants(self.spec, {"fluids": [["warm", "sea"]]})
        self.assertEqual([s["prepared_solution_sha256"] for s in v.spec["stages"]], ["warm", "sea"])

    def test_input_round_trip(self):
        page = ExperimentDesignerPage(self.ctx)
        self.addCleanup(page.deleteLater)
        self.addCleanup(page.close)
        page.select_revision("v")
        self.assertFalse(hasattr(page, "create_history"))
        self.assertEqual(page._selected_factors(), {})
        page.job.ranks.setValue(2)
        page.schedule.item(0, 2).setText("4")
        page.build_preview()
        request, = page._inputs()
        self.assertEqual(request.stages[0]["duration_s"], 4 * 86400)
        saved = self.ctx.compute.archive_input(request)
        self.assertEqual(sha256(saved.read_bytes()).hexdigest(), saved.stem)
        self.assertEqual(json.loads(saved.read_bytes())["model"], request.spec)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            page.submit()
        run = self.catalog.query("SELECT * FROM runs WHERE status='QUEUED'")[0]
        self.assertEqual(run["sample_id"], "specimen")
        page.restore_experiment(run["experiment_id"])
        self.assertEqual(float(page.schedule.item(0, 2).text()), 4.)
        adapter = ProductionAdapter(self.catalog, outbox_dir=self.root/"out")
        ticket = adapter.create_ticket(run["id"])
        self.assertTrue(ticket.allowed, ticket.reason)
        reader = ProductionConsumer(self.catalog, self.root/"out", self.root/"plans")
        ok, _, plan = reader.build_plan(ticket.ticket_path)
        self.assertTrue(ok)
        self.assertEqual(plan["request"]["spec"], request.spec)
        self.assertFalse(plan["execute"])
        self.assertEqual(plan["resources"]["mpi_ranks"], 2)
        from frreact_desktop.core import pending
        with self.assertRaises(ValueError):
            pending.update(self.ctx, run["id"], settings=page.job.values())
        with self.assertRaises(ValueError):
            pending.update(self.ctx, run["id"], withdraw=True)
        payload = json.loads(Path(ticket.ticket_path).read_bytes())
        payload["resources"]["mpi_ranks"] = 3
        Path(ticket.ticket_path).write_text(json.dumps(payload))
        self.assertFalse(reader.validate(ticket.ticket_path).ok)
        payload["resources"]["mpi_ranks"] = 2
        Path(ticket.ticket_path).write_text(json.dumps(payload))
        saved.write_text("{}")
        self.assertFalse(reader.validate(ticket.ticket_path).ok)

    def test_preflight_rejects_unbound_or_stale(self):
        v, = build_variants(self.spec, {})
        req = request_from_variant("p", "v", v)
        req.spec["minerals"][0]["inventory_mol"] = 30.
        self.assertFalse(self.ctx.compute.submit(req).accepted)
        self.assertFalse(self.ctx.compute.request_dir.exists())

    def test_editor_invalidation(self):
        page = ExperimentDesignerPage(self.ctx)
        self.addCleanup(page.deleteLater)
        self.addCleanup(page.close)
        page.build_preview()
        page.schedule.cellWidget(0, 4).setCurrentText("年")
        self.assertIsNone(page._preview)
        page._put_values(1, [["88", "92"], ["93", "99"]])
        page.factor_table.item(1, 0).setCheckState(Qt.Checked)
        page.build_preview()
        self.assertEqual([r.stages[1]["temperature_C"] for r in page._inputs()], [92, 99])
        self.assertEqual(self.spec["stages"][1]["temperature_C"], 90.)

    def test_ct_grid_preflight_before_submission(self):
        from zipfile import ZipFile
        from frreact_desktop.ui.compute_manager import NewRunDialog
        model = deepcopy(self.spec)
        ct = model["ct_source"]
        codes = [2,8,13,21,94]
        raw = bytes(codes[i % len(codes)] for i in range(12**3))
        ct["class_voxel_counts"] = {str(k):raw.count(k) for k in codes}
        path = self.root/"ct.zip"
        with ZipFile(path,"w") as archive:
            archive.writestr("labels.raw",raw)
        ct["archive_sha256"] = sha256(path.read_bytes()).hexdigest()
        meta = dict(container=str(path),roi_id=ct["roi_id"],arrays=dict(rock_phase_labels=dict(
            shape_zyx=[12]*3,axis_order="ZYX",sha256=sha256(raw).hexdigest(),dtype="uint8",member="labels.raw")))
        model["materials"][-1].update(material_kind="fill",initial_state="reopened",porosity=1.,
                                      solid_mineral_fractions={},restricted_precipitation_phases=["Salt"])
        model["minerals"].append(dict(name="Salt",permission="equilibrium",finite=True,molar_volume_m3_mol=1e-5))
        for row in model["materials"]:
            row["phase_rules"] = {p:dict(site=dict(priority=1,weight=1.),volume=True,dissolve=True)
                                  for p in ("Quartz","Magnetite","Salt")}
        derive(model)
        self.catalog.upsert_database(DatabaseRef(id="db",name="Test",sha256="a"*64,minerals=["Quartz","Magnetite","Salt"]))
        self.catalog.upsert_revision(ModelRevision(id="v2",name="r0002",model_id="m",revision=2,
                                                  spec=model,content_hash=scientific_hash(model)))
        dialog = NewRunDialog(self.ctx)
        self.addCleanup(dialog.deleteLater)
        dialog.revision_combo.setCurrentIndex(dialog.revision_combo.findData("v2"))
        dialog.job.ranks.setValue(2)
        request = dialog._build_request()
        with patch.object(self.catalog,"get_field_set",return_value={"meta_json":json.dumps(meta)}), \
                patch.object(dialog,"_build_request",return_value=request):
            dialog.run_preflight()
            text = dialog.preview.toPlainText()
            self.assertIn("64/64",text)
            self.assertIn("区 2、21",text)
            self.assertIn("界面区 94",text)
            self.assertTrue(dialog.submit_button.isEnabled(),text)
            request.spec["materials"][3]["phase_rules"]["Quartz"]["site"] = None
            dialog.run_preflight()
            text = dialog.preview.toPlainText()
            self.assertIn("ZYX (0, 0, 0)",text)
            self.assertIn("沉淀权限冲突 Quartz",text)
            self.assertFalse(dialog.submit_button.isEnabled())
            path.write_bytes(b"damaged")
            dialog.run_preflight()
            self.assertIn("指纹",dialog.preview.toPlainText())
            self.assertFalse(dialog.submit_button.isEnabled())

    def test_task_metadata_and_preflight(self):
        from frreact_desktop.ui.compute_manager import NewRunDialog
        page = ExperimentDesignerPage(self.ctx)
        self.addCleanup(page.deleteLater)
        page.build_preview()
        before, = page._inputs()
        self.assertIn("SEM-2", before.title)
        grid = page.factor_table.item(0, 0)
        self.assertNotIn(" / ", page.factor_table.item(0, 2).text())
        grid.setCheckState(Qt.Checked)
        self.assertIn(" / ", page.factor_table.item(0, 2).text())
        grid.setCheckState(Qt.Unchecked)
        page.job.title.setText("流体路径")
        page.job.ranks.setValue(3)
        self.assertFalse(hasattr(page.job, "memory"))
        page.build_preview()
        req, = page._inputs()
        self.assertEqual(req.title, "流体路径")
        self.assertEqual(req.resources(), dict(mpi_ranks=3, requested_cores=3, component_groups=1))
        self.assertEqual(self.ctx.compute.identity(before), self.ctx.compute.identity(req))
        page.job.ranks.setValue(5)
        self.assertFalse(page.submit_button.isEnabled())
        page.build_preview()
        self.assertEqual(page._preview.blocked, 1)
        page.job.ranks.setValue(2)
        page._put_values(1, [["88", "92"], ["93", "99"]])
        page.factor_table.item(1, 0).setCheckState(Qt.Checked)
        page.build_preview()
        self.assertEqual(len({r.title for r in page._inputs()}), 2)
        dialog = NewRunDialog(self.ctx)
        self.addCleanup(dialog.deleteLater)
        dialog.job.ranks.setValue(2)
        self.assertEqual(dialog._build_request().requested_cores, 2)
        dialog.run_preflight()
        dialog.job.ranks.setValue(1)
        self.assertFalse(dialog.submit_button.isEnabled())

    def test_edit_and_withdraw(self):
        from frreact_desktop.core import pending
        from frreact_desktop.ui.compute_manager import ComputeManagerPage
        root = self.root / "SEM-2"
        root.mkdir()
        (root/"project.json").write_text(json.dumps(dict(id="p", name="SEM-2",
                                  meta={"schema":"frreact.desktop-project/1"})))
        self.catalog.execute("UPDATE projects SET store_path=? WHERE id='p'", (str(root),))
        self.ctx.production.outbox_dir = self.root / "out"
        self.ctx.production.outbox_dir.mkdir()
        page = ExperimentDesignerPage(self.ctx)
        self.addCleanup(page.deleteLater)
        page.job.title.setText("试算")
        page.job.ranks.setValue(2)
        page.build_preview()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            page.submit()
        run = self.catalog.query("SELECT * FROM runs WHERE status='QUEUED'")[0]
        key = run["id"]
        path = self.ctx.compute.request_dir / (key+".json")
        old = self.catalog.run_params(key)
        page.job.title.setText("改名")
        page.job.ranks.setValue(3)
        settings = page.job.values()
        pending.update(self.ctx, key, settings=settings, expected_input=old["request"])
        revised = self.catalog.run_params(key)
        self.assertEqual(self.catalog.get_run(key)["title"], "改名")
        self.assertEqual(revised["request"]["mpi_ranks"], 3)
        self.assertEqual(json.loads(path.read_bytes())["input"], revised["input"])
        self.assertNotEqual(revised["input"], old["input"])
        with self.assertRaises(ValueError):
            pending.update(self.ctx, key, withdraw=True, expected_input=old["request"])
        page.restore_experiment(run["experiment_id"])
        self.assertEqual(page.job.ranks.value(), 2)
        self.assertEqual(page.job.title.text(), "试算")
        manager = ComputeManagerPage(self.ctx)
        self.addCleanup(manager.deleteLater)
        manager.select_runs([key])
        self.assertIn("3 MPI", manager.detail.toPlainText())
        self.assertFalse(manager.edit_button.isHidden())
        self.assertEqual(manager.table.item(0, 1).text(), "待生成工单")
        self.assertEqual(manager.delete_button.text(), "撤销并删除…")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            manager._delete()
        self.assertFalse(self.catalog.get_run(key))
        self.assertFalse(path.exists())
        self.assertTrue(all(Path(x["input"]["path"]).exists() for x in (old, revised)))
        self.assertTrue(self.catalog.scalar("SELECT id FROM experiments WHERE id=?", (run["experiment_id"],)))

    def test_mpi_copy_and_legacy_donor(self):
        from frreact_desktop.core.authoring import mpi_defaults
        from frreact_desktop.core.object_model import Run
        from frreact_desktop.core.model_copy import list_copy_sources
        from frreact_desktop.ui.compute_manager import NewRunDialog
        mpi = dict(mpi_ranks=4, component_groups=2)
        self.catalog.upsert_project(Project(id="q", name="donor"))
        self.catalog.upsert_model(Model(id="d", project_id="q", name="original"))
        self.catalog.upsert_revision(ModelRevision(id="donor", name="source", model_id="d", spec={}))
        self.catalog.upsert_run(Run(id="native", name="observed", project_id="q", source="imported",
            model_revision_id="donor", meta={"campaign_role": "geohistory"}, params={"live": mpi}))
        source = next(r["spec"] for r in list_copy_sources(self.catalog) if r["id"] == "donor")
        self.assertEqual(source["mpi"], mpi)
        new = copy_parameters(self.spec, source, {}, ["mpi"], "donor")
        self.assertEqual(new["mpi"], mpi)
        without = copy_parameters(self.spec, source, {}, list(set(GROUPS) - {"mpi"}), "donor")
        self.assertFalse(mpi_defaults(self.catalog, "v", without))
        legacy = deepcopy(self.spec)
        legacy["parameter_sources"] = [dict(revision_id="donor", groups=sorted(set(GROUPS)-{"mpi"}))]
        self.catalog.upsert_revision(ModelRevision(id="v", name="r0001", model_id="m", spec=legacy))
        page = ExperimentDesignerPage(self.ctx)
        self.addCleanup(page.deleteLater)
        page.select_revision("v")
        self.assertEqual(page.job.ranks.value(), 4)
        self.assertEqual(page.job.groups.currentData(), 2)
        page.job.ranks.setValue(3)
        self.assertEqual(page.job.groups.currentData(), 1)
        self.assertEqual(page.job.groups.findData(2), -1)
        dialog = NewRunDialog(self.ctx)
        self.addCleanup(dialog.deleteLater)
        dialog.revision_combo.setCurrentIndex(dialog.revision_combo.findData("v"))
        self.assertEqual(dialog._build_request().component_groups, 2)
        self.assertNotIn("mpi", self.ctx.project_service.model_spec("v"))

    def test_mpi_waits_for_resource_handoff(self):
        page = ExperimentDesignerPage(self.ctx)
        self.addCleanup(page.deleteLater)
        busy = Budget(4, 1, 8, 4, 3, campaign_active=True, reserved_cores=3)
        self.ctx.compute.probe.budget = lambda: busy
        page.job.load_mpi(dict(mpi_ranks=4, component_groups=2))
        page.build_preview()
        req, = page._inputs()
        self.assertNotIn("requested_memory_gb", req.resources())
        req.component_groups = 3
        self.assertFalse(self.ctx.compute.preflight(req).approved)
        req.component_groups = 2
        result = self.ctx.compute.submit(req)
        self.assertTrue(result.accepted)
        adapter = ProductionAdapter(self.catalog, outbox_dir=self.root/"out")
        adapter.probe.budget = lambda: busy
        self.assertFalse(adapter.create_ticket(result.run_id).allowed)
        self.assertFalse(list((self.root/"out").iterdir()))
        adapter.probe.budget = lambda: Budget(4, 4, 8, 4, 0)
        ticket = adapter.create_ticket(result.run_id)
        self.assertTrue(ticket.allowed, ticket.reason)
        data = json.loads(Path(ticket.ticket_path).read_bytes())
        self.assertEqual(data["resources"]["component_groups"], 2)
        self.assertNotIn("requested_memory_gb", data["resources"])
        self.assertEqual(json.loads(Path(data["input"]["path"]).read_bytes())["resources"], req.resources())

    def test_plan_delete_keeps_run_and_can_restore(self):
        from frreact_desktop.core.removal import restore
        page = ExperimentDesignerPage(self.ctx)
        self.addCleanup(page.deleteLater)
        page.build_preview()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            page.submit()
        run = self.catalog.query("SELECT * FROM runs WHERE status='QUEUED'")[0]
        key = run["experiment_id"]
        page.restore_experiment(key)
        self.assertFalse(page.delete_design.isHidden())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.No):
            page.delete_design.click()
        self.assertTrue(self.catalog.list_experiments())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            page.delete_design.click()
        self.assertFalse(self.catalog.list_experiments())
        self.assertIsNone(page._saved_matrix)
        self.assertEqual(dict(self.catalog.get_run(run["id"])), dict(run))
        self.assertEqual(self.catalog.scalar("SELECT COUNT(*) FROM desktop_scenarios"), 0)
        restore(self.catalog, "experiment", key)
        self.assertEqual(self.catalog.scalar("SELECT COUNT(*) FROM desktop_scenarios"), 1)

    def test_delete_matrix_branch_and_last_row(self):
        from frreact_desktop.core.design_removal import inspect_design, apply_designs
        from frreact_desktop.ui.project_explorer import ProjectExplorer
        page = ExperimentDesignerPage(self.ctx)
        self.addCleanup(page.deleteLater)
        page._put_values(1, [["88", "92"], ["93", "99"]])
        page.factor_table.item(1, 0).setCheckState(Qt.Checked)
        page.build_preview()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            page.submit()
        self.catalog.execute("DELETE FROM runs WHERE project_id='p'")
        key = self.catalog.list_experiments()[0]["id"]
        rows = self.catalog.query("SELECT * FROM scenarios ORDER BY title")
        self.assertEqual(len(rows), 2)
        page.restore_experiment(key)
        item = inspect_design(self.catalog, "scenario", rows[0]["id"])
        self.assertTrue(item.permanent)
        apply_designs(self.catalog, [item])
        self.ctx.changed()
        page.job.title.setText("保留的方案")
        page.build_preview()
        self.assertEqual([req.stages[1]["temperature_C"] for req in page._inputs()], [99.])
        self.assertEqual(self.catalog.scalar("SELECT COUNT(*) FROM scenarios"), 1)
        explorer = ProjectExplorer(self.ctx)
        self.addCleanup(explorer.deleteLater)
        last, = explorer.tree.findItems(rows[1]["title"], Qt.MatchExactly | Qt.MatchRecursive)
        explorer.tree.setCurrentItem(last)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            explorer._delete_selected()
        self.assertFalse(self.catalog.scalar("SELECT COUNT(*) FROM experiments"))
        self.assertFalse(self.catalog.scalar("SELECT COUNT(*) FROM scenarios"))
        self.assertEqual(self.ctx.project_service.model_spec("v"), self.spec)
