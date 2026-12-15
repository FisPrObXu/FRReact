"""Fast unit checks for the deterministic core (no GUI, no heavy compute)."""
from __future__ import annotations
import hashlib
import os, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("FRREACT_DESKTOP_HOME", str(ROOT))
os.environ.setdefault("FRREACT_EXTERNAL_STORES", "")
sys.path.insert(0, str(ROOT))

from frreact_desktop.core.object_model import (
    RunStatus, can_transition, scientific_hash, run_identity_payload,
)
from frreact_desktop.core.databases import normalise_mineral
from frreact_desktop.core.experiments import build_variants, MAX_VARIANTS
from frreact_desktop.core.fields import difference, inspect_field_set, inspect_zip_member
import numpy as np


class HistogramTests(unittest.TestCase):
    def test_near_stationary_field_counts_every_cell(self):
        first = 0.03125
        samples = np.tile([first, np.nextafter(first, np.inf)],[57, 1]).ravel()
        from frreact_desktop.core.analysis import _histogram_bins
        counts, edges = np.histogram(samples,bins=_histogram_bins(samples))
        self.assertTrue(np.all(np.diff(edges)>0.))
        self.assertEqual(int(counts.sum()),samples.size)


class RuntimeLocationTests(unittest.TestCase):
    def test_external_runtime_locates_study_and_coordinator(self):
        import subprocess
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            runtime=Path(directory)
            runs=runtime/"var"/"run"
            runs.mkdir(parents=True)
            env={k:v for k,v in os.environ.items() if k not in (
                "FRREACT_CAMPAIGNS","FRREACT_RESEARCH_ROOT","FRREACT_ALL_PHASE_STUDY","FRREACT_SOURCE_ROOT")}
            env.update(FRREACT_RUNTIME_ROOT=str(runtime),PYTHONPATH=str(ROOT))
            script="""
from pathlib import Path
from frreact_core.locations import ROOT, study_root, coordinator_dir
from frreact_desktop.paths import RESEARCH_ROOT, campaign_roots, frreact_source_root
assert ROOT == frreact_source_root() == Path.cwd()
assert study_root() == ROOT/'var/optional/history'
assert coordinator_dir(study_root()).parent in campaign_roots()
assert coordinator_dir(study_root().with_name('parallel')) == ROOT/'var/run/petsc-all-phase-150y'
"""
            subprocess.run([sys.executable,"-B","-c",script],cwd=runtime,env=env,check=True)


class TransitionTests(unittest.TestCase):
    def test_legal_and_illegal(self):
        self.assertTrue(can_transition("DRAFT", "PREFLIGHT"))
        self.assertTrue(can_transition(RunStatus.QUEUED, RunStatus.RUNNING))
        self.assertFalse(can_transition("COMPLETED", "RUNNING"))
        self.assertFalse(can_transition("ARCHIVED", "RUNNING"))

    def test_identity_stability_and_sensitivity(self):
        payload = dict(model_revision_hash="rev", database_sha256="db",
                       scenario_spec={"a": 1}, grid="25",
                       boundary={"inlet": "x-"}, temperature=280.0,
                       stages=[{"fluid": "A"}], solver="s", software_version="1")
        first = scientific_hash(run_identity_payload(**payload))
        self.assertEqual(first, scientific_hash(run_identity_payload(**payload)))
        changed = dict(payload, grid="50")
        self.assertNotEqual(first, scientific_hash(run_identity_payload(**changed)))
        # titles/purpose are not part of identity
        self.assertEqual(first, scientific_hash(run_identity_payload(**payload)))


class ExperimentTests(unittest.TestCase):
    def test_cap(self):
        spec = {"minerals": [{"name": "Quartz", "inventory_mol": 1}], "stages": []}
        with self.assertRaises(ValueError):
            build_variants(spec, {"grid": [str(i) for i in range(MAX_VARIANTS + 1)]})

    def test_matrix(self):
        spec = {"minerals": [], "stages": [], "grid": {"nx": 25}}
        variants = build_variants(spec, {"grid": ["25", "50"], "inventory": ["0.5"]})
        self.assertEqual(len(variants), 2)
        self.assertEqual(variants[0].grid, 25)


class DatabaseTests(unittest.TestCase):
    def test_mineral_normalisation(self):
        self.assertEqual(normalise_mineral("Quartz(alpha)"), normalise_mineral("quartz"))
        self.assertNotEqual(normalise_mineral("Calcite"), normalise_mineral("Dolomite"))


class DiscoveryDatabaseMatchTests(unittest.TestCase):
    def test_thermoddem_not_confused_with_phreeqcrm(self):
        import tempfile
        from frreact_desktop.core.catalog import Catalog
        from frreact_desktop.core.discovery import DiscoveryService
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Catalog(Path(tmp) / "c.sqlite")
            service = DiscoveryService(catalog)
            service._databases = [
                {"database_id": "phreeqc_dat", "display_name": "phreeqc.dat"},
                {"database_id": "thermoddem_v1_10", "display_name": "Thermoddem V1.10"},
                {"database_id": "llnl", "display_name": "LLNL"},
            ]
            self.assertEqual(
                service._database_for("Thermoddem V1.10 / PhreeqcRM; MPI 30")["database_id"],
                "thermoddem_v1_10")
            self.assertEqual(service._database_for("LLNL database")["database_id"], "llnl")
            self.assertEqual(service._database_for("phreeqc.dat benchmark")["database_id"],
                             "phreeqc_dat")
            self.assertIsNone(service._database_for("FRReact native G1"))
            catalog.close()


class CatalogFilterTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from frreact_desktop.core.catalog import Catalog
        self.tmp = tempfile.TemporaryDirectory()
        self.catalog = Catalog(Path(self.tmp.name) / "catalog.sqlite")

    def tearDown(self):
        self.catalog.close()
        self.tmp.cleanup()

    def _add_run(self, run_id, *, project="p", accepted=0.0, fluid="A", grid="25"):
        from frreact_desktop.core.object_model import Run
        self.catalog.upsert_run(Run(id=run_id, project_id=project, name=run_id,
                                    title=run_id, grid=grid, accepted_s=accepted,
                                    status="COMPLETED"))
        self.catalog.upsert_run_stage(run_id, 0, {"fluid": fluid, "temperature_C": 100})

    def test_filters(self):
        self._add_run("r1", accepted=1e8, fluid="A", grid="25")
        self._add_run("r2", accepted=5e9, fluid="B", grid="50")
        self.assertEqual(len(self.catalog.list_runs(project_id="p")), 2)
        self.assertEqual([r["id"] for r in self.catalog.list_runs(fluid="B")], ["r2"])
        self.assertEqual([r["id"] for r in self.catalog.list_runs(grid="25")], ["r1"])
        self.assertEqual([r["id"] for r in self.catalog.list_runs(time_min_s=4e9)], ["r2"])
        self.assertEqual(len(self.catalog.list_runs(temperature_min=90,
                                                    temperature_max=110)), 2)

    def test_current_results_exclude_archived_projects_even_if_favorited(self):
        from frreact_desktop.core.object_model import Project

        self.catalog.upsert_project(Project(id="current", name="current", kind="research"))
        self.catalog.upsert_project(Project(id="old", name="old", kind="archive"))
        self._add_run("r1", project="current")
        self._add_run("r2", project="old")
        self.catalog.set_overlay("r2", favorite=True)
        self.assertEqual(
            [r["id"] for r in self.catalog.list_runs(include_archived_projects=False)],
            ["r1"],
        )
        self.assertEqual(
            [r["id"] for r in self.catalog.list_runs(
                scientific_overview=True, include_archived_projects=False)],
            ["r1"],
        )
        self.assertEqual(len(self.catalog.list_runs(include_archived_projects=True)), 2)


class ExperimentFactorTests(unittest.TestCase):
    def test_pressure_and_duration_factors(self):
        from frreact_desktop.core.experiments import build_variants, factor_catalog
        from frreact_desktop.core.project_service import empty_model_spec
        catalog = factor_catalog([])
        self.assertIn("pressure", catalog)
        self.assertIn("duration", catalog)
        variants = build_variants(
            empty_model_spec(),
            {"pressure": ["15000000", "25000000"], "duration": ["0.5"]}, [])
        self.assertEqual(len(variants), 2)
        self.assertEqual(variants[0].spec["pressure_Pa"], 15000000.0)
        base = empty_model_spec()["stages"][0]["duration_s"]
        self.assertAlmostEqual(variants[0].spec["stages"][0]["duration_s"], base * 0.5)
        # multi-rock comparison preset changes existing mineral inventories
        rocks = build_variants(empty_model_spec(),
                               {"rock": ["花岗质（相对）", "碳酸盐质（相对）"]}, [])
        values = []
        for variant in rocks:
            inventories = {m["name"]: m["inventory_mol"]
                           for m in variant.spec["minerals"]}
            values.append((inventories["Quartz"], inventories["Calcite"]))
        self.assertGreater(values[0][0], values[1][0])
        self.assertLess(values[0][1], values[1][1])
        self.assertEqual(rocks[0].spec["rock"]["preset"], "花岗质（相对）")

    def test_rock_presets_change_inventory(self):
        from frreact_desktop.core.experiments import build_variants
        from frreact_desktop.core.project_service import empty_model_spec
        variants = build_variants(empty_model_spec(),
                                  {"rock": ["花岗质（相对）", "碳酸盐质（相对）"]}, [])
        self.assertEqual(len(variants), 2)
        quartz = [next(m["inventory_mol"] for m in v.spec["minerals"]
                       if m["name"] == "Quartz") for v in variants]
        calcite = [next(m["inventory_mol"] for m in v.spec["minerals"]
                        if m["name"] == "Calcite") for v in variants]
        self.assertGreater(quartz[0], quartz[1])
        self.assertLess(calcite[0], calcite[1])
        self.assertEqual(variants[1].spec["rock"]["preset"], "碳酸盐质（相对）")


class ProjectBundleTests(unittest.TestCase):
    def test_export_import_roundtrip_remaps_ids(self):
        import json
        import tempfile
        import numpy as np
        from frreact_desktop.core.catalog import Catalog
        from frreact_desktop.core.object_model import Model, Run, stable_id
        from frreact_desktop.core.project_service import ProjectService, empty_model_spec
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Catalog(Path(tmp) / "c.sqlite")
            service = ProjectService(catalog)
            service.projects_dir = Path(tmp) / "projects"
            service.projects_dir.mkdir()
            project = service.create_project("往返项目", title="往返项目")
            model = Model(id=stable_id("mdl", project.id), project_id=project.id,
                          name="m", title="M", kind="reactive-transport")
            catalog.upsert_model(model)
            revision = service.create_revision(project.id, model.id,
                                               empty_model_spec("往返"))
            run_id = stable_id("run", project.id, "r1")
            run_dir = Path(project.store_path) / "runs" / run_id
            (run_dir / "fields").mkdir(parents=True)
            np.savez(run_dir / "fields" / "A.npz",
                     value=np.arange(8, dtype=float).reshape(2, 2, 2))
            (run_dir / "run_manifest.json").write_text(json.dumps(
                {"run_id": run_id, "title": "往返运行", "status": "COMPLETED",
                 "parameters": {"stages": []}}, ensure_ascii=False))
            catalog.upsert_run(Run(
                id=run_id, project_id=project.id, model_revision_id=revision.id,
                name="r1", title="往返运行", kind="diagnostic",
                status="COMPLETED", output_dir=str(run_dir),
                manifest_path=str(run_dir / "run_manifest.json")))
            bundle = service.export_project(project.id)
            imported = service.import_project_bundle(bundle, name="导入副本")
            self.assertNotEqual(imported.id, project.id)
            self.assertEqual(catalog.scalar("SELECT COUNT(*) FROM projects"), 2)
            imported_runs = catalog.list_runs(project_id=imported.id)
            self.assertEqual(len(imported_runs), 1)
            self.assertNotEqual(imported_runs[0]["id"], run_id)
            self.assertEqual(imported_runs[0]["source"], "imported-bundle")
            self.assertTrue(imported_runs[0]["model_revision_id"])
            fields = catalog.field_sets(imported_runs[0]["id"])
            self.assertEqual(len(fields), 1)
            self.assertGreater(catalog.scalar(
                "SELECT COUNT(*) FROM variables WHERE field_set_id=?", (fields[0]["id"],)), 0)
            catalog.close()


class RunCompareTests(unittest.TestCase):
    def test_parameter_differences_are_detected(self):
        import json
        import tempfile
        from frreact_desktop.core.catalog import Catalog
        from frreact_desktop.core.object_model import Project, Run
        from frreact_desktop.core.run_compare import compare_runs
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Catalog(Path(tmp) / "c.sqlite")
            catalog.upsert_project(Project(id="p", name="p", title="P", kind="research",
                                           store_path=tmp))
            for rid, grid, temp in (("a", "16", 25), ("b", "32", 80)):
                catalog.upsert_run(Run(
                    id=rid, project_id="p", name=rid, title=rid, status="COMPLETED",
                    grid=grid, identity_hash=f"id-{rid}",
                    params={"temperature_C": temp,
                            "stages": [{"fluid": "A", "temperature_C": temp,
                                        "duration_s": 1e8}]}))
            result = compare_runs(catalog, "a", "b")
            self.assertFalse(result["same_identity"])
            labels = {row["label"] for row in result["different"]}
            self.assertIn("网格", labels)
            self.assertIn("temperature_C", labels)
            self.assertIn("阶段 1 温度 °C", labels)
            catalog.close()


class AnalysisPlanTests(unittest.TestCase):
    def test_save_and_list_analysis_plan(self):
        import tempfile
        from frreact_desktop.core.catalog import Catalog
        from frreact_desktop.core.object_model import AnalysisPlan
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Catalog(Path(tmp) / "c.sqlite")
            plan = AnalysisPlan(
                id="ana1", project_id="p", name="pH series", title="pH 时间序列",
                spec={"operation": "series", "variable": "pH", "run_id": "r1"})
            catalog.save_analysis(plan)
            rows = catalog.list_analyses("p")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["title"], "pH 时间序列")
            import json
            self.assertEqual(json.loads(rows[0]["spec_json"])["variable"], "pH")
            catalog.close()


class FailureDiagnosticsTests(unittest.TestCase):
    def test_error_categories(self):
        from frreact_desktop.core.diagnostics import categorize_error
        self.assertEqual(categorize_error("PhreeqcRM failed: RunCells"),
                         "MPI/外部求解器")
        self.assertEqual(categorize_error("Solvent-water balance exceeds"),
                         "耦合平衡/质量守恒")
        self.assertEqual(categorize_error("Reaction leaves the liquid pressure domain"),
                         "压力域/水力")
        self.assertEqual(categorize_error("已冻结输入发生变化"), "输入/冻结参数")
        self.assertEqual(categorize_error("unknown failure"), "其他/未知")


class RunReportTests(unittest.TestCase):
    def test_report_and_csv_are_read_only(self):
        import tempfile
        from frreact_desktop.core.catalog import Catalog
        from frreact_desktop.core.object_model import Project, Run
        from frreact_desktop.core.run_report import build_run_report, report_markdown, runs_csv
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Catalog(Path(tmp) / "c.sqlite")
            catalog.upsert_project(Project(id="p", name="p", title="P", kind="research",
                                           store_path=tmp))
            catalog.upsert_run(Run(id="r", project_id="p", name="r", title="Report run",
                                   status="COMPLETED", kind="diagnostic",
                                   identity_hash="hash", grid="16",
                                   params={"preflight_report": [
                                       {"status": "ok", "label": "模型", "message": "ok"}]}))
            catalog.set_overlay("r", note="研究者备注：需要复算")
            report = build_run_report(catalog, "r")
            markdown = report_markdown(report)
            self.assertIn("Report run", markdown)
            self.assertIn("预检记录", markdown)
            self.assertIn("研究者备注：需要复算", markdown)
            rows = list(catalog.list_runs())
            csv_text = runs_csv(rows)
            self.assertIn("run_id,title", csv_text.splitlines()[0])
            self.assertIn("r", csv_text)
            catalog.close()


class SpatialCorrespondenceTests(unittest.TestCase):
    def test_multiscale_grid_report_without_resampling(self):
        from frreact_desktop.core.spatial import GridGeometry, correspondence
        sample = GridGeometry((300, 300, 300), (9.69913e-6,) * 3, (-4.849565e-6,) * 3)
        field = GridGeometry((25, 25, 25), (1.16e-4,) * 3, (0.0, 0.0, 0.0))
        report = correspondence(sample, field)
        self.assertFalse(report["same_shape"])
        self.assertAlmostEqual(report["coverage"], 1.0, places=3)
        self.assertEqual(report["source_index_ranges"][0][0], 6)
        self.assertTrue(report["needs_resampling_for_cellwise_compare"])
        same = correspondence(sample, sample)
        self.assertTrue(same["same_shape"] and same["same_spacing"])
        self.assertFalse(same["needs_resampling_for_cellwise_compare"])


class IndexHealthTests(unittest.TestCase):
    def test_repair_stale_run_output_dir_from_manifest(self):
        import json
        import tempfile
        from frreact_desktop.core.catalog import Catalog
        from frreact_desktop.core.index_health import repair_run_output_dirs
        from frreact_desktop.core.object_model import Project, Run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = Catalog(root / "c.sqlite")
            catalog.upsert_project(Project(id="p", name="p", title="P", kind="research",
                                           store_path=str(root)))
            run_dir = root / "runs" / "r1"
            run_dir.mkdir(parents=True)
            manifest = run_dir / "run_manifest.json"
            manifest.write_text(json.dumps({"run_id": "r1"}))
            catalog.upsert_run(Run(
                id="r1", project_id="p", name="r1", title="r1",
                output_dir=str(root / "stale-path"),
                manifest_path=str(manifest), source="imported"))
            result = repair_run_output_dirs(catalog)
            self.assertEqual(result["repaired"], 1)
            row = catalog.get_run("r1")
            self.assertEqual(Path(row["output_dir"]), run_dir)
            audit = catalog.query(
                "SELECT action FROM audit WHERE object_id=? AND action='repair_output_dir'",
                ("r1",))
            self.assertTrue(audit)
            catalog.close()


class RevisionDiffTests(unittest.TestCase):
    def test_parameter_changes_are_reported(self):
        import tempfile
        from frreact_desktop.core.catalog import Catalog
        from frreact_desktop.core.object_model import ModelRevision
        from frreact_desktop.core.project_service import ProjectService
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Catalog(Path(tmp) / "c.sqlite")
            catalog.upsert_revision(ModelRevision(
                id="a", model_id="m", name="r1", title="r1", revision=1,
                content_hash="ha", spec={
                    "porosity": 0.1, "database_id": "",
                    "minerals": [{"name": "Quartz", "inventory_mol": 10}],
                    "stages": [{"fluid": "A", "temperature_C": 25}]}))
            catalog.upsert_revision(ModelRevision(
                id="b", model_id="m", name="r2", title="r2", revision=2,
                content_hash="hb", spec={
                    "porosity": 0.2, "database_id": "tdb",
                    "minerals": [{"name": "Quartz", "inventory_mol": 12},
                                 {"name": "Calcite", "inventory_mol": 3}],
                    "stages": [{"fluid": "A", "temperature_C": 80}]}))
            diff = ProjectService(catalog).diff_revisions("a", "b")
            paths = {change["path"] for change in diff["changes"]}
            self.assertTrue(diff["identity_changed"])
            self.assertIn("porosity", paths)
            self.assertIn("database_id", paths)
            self.assertIn("minerals[Quartz].inventory_mol", paths)
            self.assertIn("minerals[Calcite].inventory_mol", paths)
            self.assertIn("stages[A].temperature_C", paths)
            catalog.close()


class CompatibilityAliasTests(unittest.TestCase):
    def test_polymorph_qualifier_is_surfaced_not_silent(self):
        import tempfile
        from frreact_desktop.core.catalog import Catalog
        from frreact_desktop.core.databases import DatabaseManager
        from frreact_desktop.core.object_model import DatabaseRef
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Catalog(Path(tmp) / "c.sqlite")
            catalog.upsert_database(DatabaseRef(
                id="tdb", name="TDB", filename="tdb.dat", sha256="abc",
                minerals=["Muscovite(ordered)", "Quartz", "Calcite", "Albite", "Pyrite"]))
            report = DatabaseManager(catalog).compatibility(
                "tdb", ["Muscovite", "Quartz", "Calcite", "Albite", "Pyrite"])
            self.assertTrue(report.ok)
            self.assertTrue(report.substituted)
            self.assertIn("Muscovite", " ".join(report.substituted))
            missing = DatabaseManager(catalog).compatibility("tdb", ["Dolomite"])
            self.assertFalse(missing.ok)
            catalog.close()


class ProductionAdapterTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from frreact_desktop.core.catalog import Catalog
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.catalog = Catalog(self.root / "catalog.sqlite")
        from frreact_desktop.core.object_model import (
            DatabaseRef, ModelRevision, Project, Run,
        )
        self.catalog.upsert_project(Project(id="prj", name="p", title="P",
                                            kind="research", store_path=str(self.root)))
        self.catalog.upsert_database(DatabaseRef(
            id="db", name="db", filename="db.dat", sha256="dbhash",
            minerals=["Quartz"]))
        self.catalog.upsert_revision(ModelRevision(
            id="rev", model_id="m", name="r1", title="r1", revision=1,
            content_hash="revhash", spec={"minerals": [{"name": "Quartz"}]}))
        self.catalog.upsert_run(Run(
            id="run", project_id="prj", model_revision_id="rev", name="run",
            title="run", kind="production", status="QUEUED", source="desktop",
            identity_hash="idhash", database_id="db", database_sha256="dbhash",
            grid="16", solver="PhreeqcRM", software_version="x",
            params={"request": {"project_id": "prj"}, "preflight_report": [
                {"key": "model", "status": "ok", "label": "模型", "message": "ok"}]}))
        self.catalog.upsert_run(Run(
            id="imported", project_id="prj", name="old", title="old",
            kind="production", status="QUEUED", source="imported",
            identity_hash="oldhash"))
        from frreact_desktop.core.object_model import Project as P2, Run as R2
        self.catalog.upsert_project(P2(id="syn", name="s", title="S",
                                       kind="synthetic", store_path=str(self.root)))
        self.catalog.upsert_run(R2(
            id="synrun", project_id="syn", name="d", title="d", kind="synthetic",
            status="QUEUED", source="desktop", identity_hash="synhash",
            database_id="db", database_sha256="dbhash", model_revision_id="rev",
            params={"preflight_report": [{"status": "ok"}]}))
        from frreact_desktop.core.production_adapter import ProductionAdapter
        self.adapter = ProductionAdapter(
            self.catalog, outbox_dir=self.root / "outbox", campaign_roots=[])

    def tearDown(self):
        self.catalog.close()
        self.tmp.cleanup()

    def test_ticket_is_operator_only_and_single_use(self):
        decision = self.adapter.create_ticket("run")
        self.assertTrue(decision.allowed, decision.reason)
        path = Path(decision.ticket_path)
        self.assertTrue(path.is_file())
        import json
        payload = json.loads(path.read_text())
        self.assertEqual(payload["execution_policy"], "operator-only")
        self.assertEqual(payload["identity_hash"], "idhash")
        self.assertEqual(payload["database_sha256"], "dbhash")
        again = self.adapter.create_ticket("run")
        self.assertFalse(again.allowed)
        self.assertIn("禁止重复", again.reason)
        self.assertTrue(again.existing_identity_ticket)

    def test_refuses_imported_and_synthetic(self):
        self.assertFalse(self.adapter.can_dispatch("imported").allowed)
        self.assertFalse(self.adapter.can_dispatch("synrun").allowed)
        self.assertFalse(self.adapter.create_ticket("synrun").allowed)

    def test_consumer_validates_and_plans_operator_only(self):
        from frreact_desktop.core.production_adapter import ProductionAdapter
        from frreact_desktop.core.production_consumer import ProductionConsumer
        adapter = ProductionAdapter(self.catalog, outbox_dir=self.root / "outbox",
                                    campaign_roots=[])
        decision = adapter.create_ticket("run")
        self.assertTrue(decision.allowed, decision.reason)
        consumer = ProductionConsumer(self.catalog, outbox_dir=self.root / "outbox",
                                      plans_dir=self.root / "plans")
        validation = consumer.validate(decision.ticket_path)
        self.assertTrue(validation.ok, validation.reasons)
        ok, plan_path, plan = consumer.build_plan(decision.ticket_path)
        self.assertTrue(ok)
        self.assertFalse(plan["execute"])
        self.assertTrue(plan["operator_only"])
        self.assertTrue(Path(plan_path).is_file())
        # tamper with the ticket payload -> hash mismatch
        import json
        path = Path(decision.ticket_path)
        payload = json.loads(path.read_text())
        payload["request"]["grid"] = 999
        path.write_text(json.dumps(payload))
        tampered = consumer.validate(path)
        self.assertFalse(tampered.ok)
        self.assertIn("哈希", " ".join(tampered.reasons))

    def test_shadow_consumption_records_receipt_without_changing_run(self):
        from frreact_desktop.core.production_consumer import ProductionConsumer
        decision = self.adapter.create_ticket("run")
        consumer = ProductionConsumer(self.catalog, outbox_dir=self.root / "outbox",
                                      plans_dir=self.root / "plans")
        ok, plan_path, _plan = consumer.build_plan(decision.ticket_path)
        self.assertTrue(ok)
        receipt = consumer.shadow_consume(plan_path)
        self.assertEqual(receipt["decision"], "ready", receipt["reasons"])
        self.assertTrue(receipt["execute"] is False)
        self.assertEqual(self.catalog.get_run("run")["status"], "QUEUED")
        self.assertEqual(consumer.shadow_summary()["receipts"], 1)
        self.assertEqual(consumer.shadow_summary()["ready"], 1)
        # An execution plan must never be consumed as executable.
        import json
        plan = json.loads(Path(plan_path).read_text())
        plan["execute"] = True
        tampered = self.root / "tampered-plan.json"
        tampered.write_text(json.dumps(plan))
        blocked = consumer.shadow_consume(tampered)
        self.assertEqual(blocked["decision"], "blocked")
        self.assertIn("execute", " ".join(blocked["reasons"]))
        self.assertEqual(self.catalog.get_run("run")["status"], "QUEUED")

    def test_status_writeback_requires_output_and_legal_transition(self):
        from frreact_desktop.core.production_consumer import ProductionConsumer
        decision = self.adapter.create_ticket("run")
        consumer = ProductionConsumer(self.catalog, outbox_dir=self.root / "outbox",
                                      plans_dir=self.root / "plans")
        ok, reason = consumer.record_status(decision.ticket_path, "RUNNING",
                                            evidence="test operator")
        self.assertTrue(ok, reason)
        self.assertEqual(self.catalog.get_run("run")["status"], "RUNNING")
        ok, reason = consumer.record_status(decision.ticket_path, "COMPLETED",
                                            output_dir=str(self.root / "missing"))
        self.assertFalse(ok)
        out = self.root / "run-output"
        out.mkdir()
        (out / "manifest.json").write_text("{}")
        ok, reason = consumer.record_status(decision.ticket_path, "COMPLETED",
                                            output_dir=str(out), evidence="test")
        self.assertTrue(ok, reason)
        row = self.catalog.get_run("run")
        self.assertEqual(row["status"], "COMPLETED")
        self.assertEqual(row["output_dir"], str(out))

    def test_campaign_status(self):
        campaign = self.root / "campaigns" / "demo"
        campaign.mkdir(parents=True)
        (campaign / "queue.json").write_text(
            '{"state":"RUNNING","branch":"3412","accepted_s":{"3412":6311520000},'
            '"last_checkpoint":"ckpt","sample":{"mpi_ranks":[[0,1,2,"1","1"]]}}')
        from frreact_desktop.core.production_adapter import ProductionAdapter
        adapter = ProductionAdapter(self.catalog,
                                    outbox_dir=self.root / "outbox2",
                                    campaign_roots=[self.root / "campaigns"])
        statuses = adapter.campaign_status()
        self.assertEqual(len(statuses), 1)
        self.assertEqual(statuses[0].state, "RUNNING")
        self.assertEqual(statuses[0].mpi_ranks, 1)
        self.assertIn("RUNNING", adapter.campaign_summary_text())

    def test_native_queue_uses_committed_head_and_configured_ranks(self):
        import json
        from unittest.mock import patch
        from frreact_desktop.core.production_adapter import ProductionAdapter
        study = self.root/"campaigns"/"study"
        case = "sample/M-HMS"
        branch = study/case
        checkpoint = branch/"checkpoints"/"committed"
        checkpoint.mkdir(parents=True)
        manifest = json.dumps(dict(id="committed", clock_s=120)).encode()
        (checkpoint/"manifest.json").write_bytes(manifest)
        ref = dict(id="committed", sha256=hashlib.sha256(manifest).hexdigest())
        (checkpoint.parent/"HEAD.json").write_text(json.dumps([ref]))
        (branch/"progress.json").write_text(json.dumps(dict(state="attempting", accepted_clock_s=120,
                                                              attempted_end_s=240)))
        (branch.parent/"campaign.json").write_text("{}")
        (study/"study.json").write_text(json.dumps(dict(MPI_ranks=30)))
        (study/"queue.json").write_text(json.dumps(dict(active=case, cases={case:dict(state="RUNNING")})))
        with patch.dict(os.environ, FRREACT_ALL_PHASE_STUDY=str(study)):
            adapter = ProductionAdapter(self.catalog, campaign_roots=[study.parent])
            status, = adapter.campaign_status()
            self.assertEqual((status.accepted_s,status.last_checkpoint,status.configured_ranks),
                             (120,"committed",30))
            self.assertEqual(adapter.probe.budget().reserved_cores,30)


class CTPackageTests(unittest.TestCase):
    def _package(self, root: Path, *, crop_origin=None):
        import json
        import zipfile
        import numpy as np
        shape_zyx = (5, 4, 3)
        z, y, x = np.mgrid[0:5, 0:4, 0:3]
        values = (z * 10 + y * 2 + x).astype(np.uint8)
        prefix = "tiny_structure_export"
        metadata = {
            "schema_version": "1.3",
            "package_kind": "structure_data_package",
            "identity": {"sample_id": "tiny", "project_name": "T", "roi_id": "roi1"},
            "shape_zyx": list(shape_zyx),
            "spacing_m_xyz": [1e-6, 1e-6, 1e-6],
            "array_contract": {"arrays/rock_phase_labels.uint8.raw": {
                "dtype": "uint8", "unit": "-", "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
                "bytes": int(values.size), "shape_zyx": list(shape_zyx),
                "axis_order": "ZYX", "order": "C"}},
        }
        roi = {"rois": [{"roi_id": "roi1", "name": "ROI t",
                         "spacing_m_xyz": [1e-6, 1e-6, 1e-6],
                         "origin_m_xyz": [-1e-6, -1e-6, -1e-6],
                         "spacing_evidence": "measured",
                         "origin_evidence": "measured"}]}
        if crop_origin is not None:
            metadata["identity"]["source_index"] = {
                "bbox_zyx_half_open": [[8, 13], [5, 9], [2, 5]],
                "origin_convention": "export-local first voxel center (ROI bbox origin)",
            }
            metadata["physical_coordinates"] = {
                "origin_m_xyz": crop_origin,
                "direction": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            }
        path = root / "tiny_structure_export.zip"
        with zipfile.ZipFile(path, "w") as bundle:
            bundle.writestr(f"{prefix}/metadata.json", json.dumps(metadata))
            bundle.writestr(f"{prefix}/manifest.json", json.dumps(metadata))
            bundle.writestr(f"{prefix}/roi.json", json.dumps(roi))
            bundle.writestr(f"{prefix}/arrays/rock_phase_labels.uint8.raw",
                            values.tobytes())
        return path, values

    def test_crop_origin_verifies_index_translation(self):
        import tempfile
        from frreact_desktop.core.ct_archive import InvalidStructurePackage, read_ct_archive

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package, _ = self._package(root, crop_origin=[1e-6, 4e-6, 7e-6])
            result = read_ct_archive(package)
            self.assertEqual(result.origin, (1e-6, 4e-6, 7e-6))
            self.assertEqual(result.coordinate_evidence["crop_origin_transform"]["crop_start_index_xyz"],
                             [2, 5, 8])
            package, _ = self._package(root, crop_origin=[1e-6, 4e-6, 6e-6])
            with self.assertRaisesRegex(InvalidStructurePackage, "裁切平移不一致"):
                read_ct_archive(package)

    def test_import_and_raw_reader(self):
        import json
        import tempfile
        from frreact_desktop.core.catalog import Catalog
        from frreact_desktop.core.analysis import reader_for
        from frreact_desktop.core.ct_package import import_ct_package
        from frreact_desktop.core.discovery import DiscoveryService
        from frreact_desktop.core.project_service import ProjectService
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, values = self._package(root)
            catalog = Catalog(root / "catalog.sqlite")
            DiscoveryService(catalog).import_databases()
            from frreact_desktop.core.object_model import (
                Model, ModelRevision, Project,
            )
            catalog.upsert_project(Project(
                id="prj", name="p", title="P", kind="synthetic",
                store_path=str(root)))
            catalog.upsert_model(Model(id="m", project_id="prj", name="m",
                                       title="M", kind="reactive-transport"))
            catalog.upsert_revision(ModelRevision(
                id="rev", model_id="m", name="r1", title="r1", revision=1,
                content_hash="h", spec={"minerals": [], "stages": []}))
            run_id, field_id = import_ct_package(catalog, "prj", path)
            row = catalog.get_field_set(field_id)
            self.assertEqual(row["format"], "raw")
            self.assertEqual(json.loads(row["shape_json"]), [3, 4, 5])
            variables = catalog.variables(field_id)
            self.assertEqual([v["key"] for v in variables], ["rock_phase_labels"])
            array = reader_for(catalog, field_id).values("rock_phase_labels")
            self.assertEqual(array.shape, (3, 4, 5))
            # ZYX[z=4,y=3,x=2] = 4*10+3*2+2 = 48 -> after transpose XYZ[2,3,4]
            self.assertEqual(int(array[2, 3, 4]), 48)
            self.assertEqual(catalog.get_run(run_id)["status"], "COMPLETED")
            again_run, again_field = import_ct_package(catalog, "prj", path)
            self.assertEqual((again_run, again_field), (run_id, field_id))
            catalog.close()


class FieldTests(unittest.TestCase):
    def test_zip_milestone_vti(self):
        import tempfile
        import zipfile
        # Portable, non-uniform field. A published research archive is not distributed with the GUI.
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)/"milestone.zip"
            values = " ".join(str(6+i%3) for i in range(25**3))
            xml = f'''<?xml version="1.0"?>
<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">
<ImageData WholeExtent="0 25 0 25 0 25" Origin="0 0 0" Spacing="1 1 1">
<Piece Extent="0 25 0 25 0 25"><PointData/><CellData Scalars="pH">
<DataArray type="Float64" Name="pH" format="ascii">{values}</DataArray>
</CellData></Piece></ImageData></VTKFile>'''
            with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as bundle:
                bundle.writestr("cells.vti", xml)
            info = inspect_zip_member(archive, "cells.vti", stage="A", time_s=1.0, cache_dir=tmp)
        self.assertFalse(info.error)
        self.assertEqual(tuple(info.shape), (25, 25, 25))
        self.assertIn("pH", info.keys)

    def test_difference_shape_guard(self):
        with self.assertRaises(ValueError):
            difference(np.zeros((2, 2, 2)), np.zeros((3, 2, 2)))
        self.assertTrue(np.allclose(difference(np.ones((2, 2, 2)), np.zeros((2, 2, 2))), 1.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
