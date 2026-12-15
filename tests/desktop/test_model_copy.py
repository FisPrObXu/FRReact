"""Cross-project model-parameter copy: classification, mapping and provenance."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("FRREACT_DESKTOP_HOME", str(ROOT))
os.environ.setdefault("FRREACT_EXTERNAL_STORES", "")
sys.path.insert(0, str(ROOT))

from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.model_copy import (
    BLOCKED, CLASS_LABELS, DIRECT, MAPPING, RECOMPUTE, apply_plan, apply_template_payload,
    build_plan, classify, copy_revision, delete_unreferenced_revision, diff_specs,
    duplicate_revision_as_model, evaluate, overwrite_revision, revision_conflict,
    revision_references, template_payload,
)
from frreact_desktop.core.object_model import Model, ModelRevision, Project


def source_spec() -> dict:
    return {
        "name": "源模型", "authoring_mode": "editable", "notes": "源",
        "ct_source": {"roi_id": "roi_src", "native_shape_zyx": [300, 300, 300],
                      "class_voxel_counts": {"1": 10, "2": 20}},
        "grid": {"nx": 25, "ny": 25, "nz": 25},
        "materials": [
            {"label": "1", "name": "源孔隙", "initial_state": "observed_void",
             "porosity": 1.0, "permeability_m2": 1e-11, "throat_fraction": None,
             "hydraulic_domain": "可达", "solid_mineral_fractions": {},
             "restricted_precipitation_phases": [], "permeability_exponent": None},
            {"label": "2", "name": "源原岩", "initial_state": "retained",
             "porosity": 0.1, "permeability_m2": 1e-16, "throat_fraction": 0.2,
             "hydraulic_domain": "可达", "solid_mineral_fractions": {"Quartz": 0.4},
             "restricted_precipitation_phases": ["Anhydrite"],
             "permeability_exponent": 3.0},
        ],
        "minerals": [
            {"name": "Quartz", "role": "reactant", "inventory_mol": 123.0,
             "finite": True, "molar_volume_m3_mol": 2.27e-5, "permission": "allowed"},
        ],
        "temperature_C": 300.0, "pressure_Pa": 1e7,
        "database_id": "db_1", "hydraulic_feedback": "throat",
        "boundary": {"inlet": "flux", "outlet": "pressure", "mode": "pressure_drop",
                     "pressure_drop_Pa": 1e5},
        "fluid": {"name": "B", "unit": "mol/L", "composition": {"Na": 1.0, "Cl": 1.0}},
        "stages": [{"fluid": "A", "temperature_C": 300.0, "duration_s": 0.8}],
        "frozen_native": {"model_file": "model.json", "model_sha256": "abc"},
    }


def target_spec() -> dict:
    spec = source_spec()
    spec.update({
        "name": "目标模型", "authoring_mode": "editable",
        "ct_source": {"roi_id": "roi_tgt", "native_shape_zyx": [200, 200, 200],
                      "class_voxel_counts": {"1": 5, "2": 7}},
        "grid": {"nx": 10, "ny": 10, "nz": 10},
        "materials": [
            {"label": "1", "name": "目标孔隙", "initial_state": "observed_void",
             "porosity": 0.9, "permeability_m2": 2e-11, "throat_fraction": None,
             "hydraulic_domain": "可达", "solid_mineral_fractions": {},
             "restricted_precipitation_phases": [], "permeability_exponent": None},
            {"label": "2", "name": "目标原岩", "initial_state": "retained",
             "porosity": 0.05, "permeability_m2": 2e-16, "throat_fraction": 0.1,
             "hydraulic_domain": "不可达", "solid_mineral_fractions": {"Quartz": 0.2},
             "restricted_precipitation_phases": [], "permeability_exponent": None},
        ],
        "minerals": [
            {"name": "Quartz", "role": "reactant", "inventory_mol": 5.0,
             "finite": False, "molar_volume_m3_mol": 2.27e-5, "permission": "allowed"},
        ],
        "temperature_C": 25.0, "pressure_Pa": 1e5,
        "database_id": "", "hydraulic_feedback": "",
        "boundary": {"inlet": "pressure", "outlet": "pressure", "mode": "flux",
                     "pressure_drop_Pa": 0.0},
        "fluid": {"name": "A", "unit": "mol/L", "composition": {"Na": 0.1}},
        "stages": [{"fluid": "A", "temperature_C": 25.0, "duration_s": 1.0}],
    })
    return spec


class ClassificationTests(unittest.TestCase):
    def test_three_safety_classes_are_present(self):
        report = classify(source_spec(), target_spec(),
                          source_project="p1", source_revision="rev1", target_project="p2")
        kinds = {item.classification for item in report.items}
        for expected in (DIRECT, MAPPING, RECOMPUTE, BLOCKED):
            self.assertIn(expected, kinds)
        self.assertTrue(any(item.path == "ct_source" and item.classification == BLOCKED
                            for item in report.items))
        self.assertTrue(any(item.path == "grid" and item.classification == BLOCKED
                            for item in report.items))
        self.assertTrue(any(item.path == "frozen_native" and item.classification == BLOCKED
                            for item in report.items))
        self.assertTrue(all(CLASS_LABELS[key] for key in (DIRECT, MAPPING, RECOMPUTE, BLOCKED)))

    def test_mineral_inventory_is_recompute_not_direct(self):
        report = classify(source_spec(), target_spec())
        item = next(item for item in report.items
                    if item.path == "minerals[Quartz].inventory_mol")
        self.assertEqual(item.classification, RECOMPUTE)
        self.assertIsNone(item.source)  # source value deliberately not carried

    def test_material_fields_require_mapping(self):
        report = classify(source_spec(), target_spec())
        material_items = [item for item in report.items if item.path.startswith("materials[")]
        self.assertTrue(material_items)
        self.assertTrue(all(item.classification == MAPPING for item in material_items))


class PlanTests(unittest.TestCase):
    def test_fluids_only_does_not_touch_geometry(self):
        src, tgt = source_spec(), target_spec()
        plan = build_plan(src, tgt, ["fluids"])
        new = apply_plan(src, tgt, plan)
        self.assertEqual(new["fluid"]["name"], "B")
        self.assertEqual(new["cts_source"] if "cts_source" in new else new["ct_source"],
                         tgt["ct_source"])
        self.assertEqual(new["grid"], tgt["grid"])
        self.assertEqual(new["materials"], tgt["materials"])

    def test_materials_without_mapping_is_refused(self):
        with self.assertRaises(ValueError):
            build_plan(source_spec(), target_spec(), ["materials"])

    def test_explicit_mapping_copies_class_parameters_only(self):
        src, tgt = source_spec(), target_spec()
        plan = build_plan(src, tgt, ["materials"], material_mapping={"1": "1", "2": "2"})
        new = apply_plan(src, tgt, plan)
        self.assertEqual(new["materials"][1]["porosity"], 0.1)
        self.assertEqual(new["materials"][1]["hydraulic_domain"], "可达")
        self.assertEqual(new["materials"][0]["name"], "源孔隙")
        # both labels were mapped explicitly; empty source values are reported and
        # never written over the target's own value
        reasons = {item["reason"] for item in plan.skipped}
        self.assertTrue(reasons)
        self.assertTrue(all("源值为空" in reason for reason in reasons))

    def test_unmapped_class_is_reported_not_silently_assigned(self):
        src, tgt = source_spec(), target_spec()
        plan = build_plan(src, tgt, ["materials"], material_mapping={"1": "1"})
        self.assertIn("2", [item["label"] for item in plan.skipped])
        self.assertNotIn("2", plan.material_updates)

    def test_blocked_geometry_never_applied(self):
        src, tgt = source_spec(), target_spec()
        plan = build_plan(src, tgt, ["grid", "reservoir", "native"])
        new = apply_plan(src, tgt, plan)
        self.assertEqual(new["ct_source"], tgt["ct_source"])
        self.assertEqual(new["grid"], tgt["grid"])
        self.assertEqual(new["frozen_native"], tgt["frozen_native"])
        self.assertIn("grid", plan.blocked)
        self.assertIn("frozen_native", plan.blocked)

    def test_source_spec_is_not_mutated(self):
        src, tgt = source_spec(), target_spec()
        before = json.loads(json.dumps(src))
        evaluate(src, tgt, ["fluids"], material_mapping={})
        self.assertEqual(src, before)

    def test_diff_lists_real_changes(self):
        src, tgt = source_spec(), target_spec()
        result = evaluate(src, tgt, ["fluids"])
        paths = {row["path"] for row in result["diff"]}
        self.assertIn("fluid", paths)
        self.assertIn("stages", paths)


class CopyRevisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="frreact-model-copy-")
        root = Path(self.tmp.name)
        self.catalog = Catalog(root / "catalog.sqlite")
        src_dir = root / "src"; tgt_dir = root / "tgt"
        src_dir.mkdir(); tgt_dir.mkdir()
        self.catalog.upsert_project(Project(id="proj_src", name="src", title="源项目",
                                           kind="research", store_path=str(src_dir)))
        self.catalog.upsert_project(Project(id="proj_tgt", name="tgt", title="目标项目",
                                           kind="research", store_path=str(tgt_dir)))
        self.catalog.upsert_model(Model(id="mdl_src", project_id="proj_src", name="m1"))
        self.catalog.upsert_model(Model(id="mdl_tgt", project_id="proj_tgt", name="m2"))
        revision = ModelRevision(id="rev_src", model_id="mdl_src", name="r0001",
                                 title="源版本", revision=1, spec=source_spec(),
                                 note="源")
        self.catalog.upsert_revision(revision)

    def tearDown(self):
        self.catalog = None
        self.tmp.cleanup()

    def test_copy_creates_target_revision_with_provenance(self):
        result = copy_revision(self.catalog, "rev_src", "proj_tgt", ["fluids"],
                               note="跨项目复制测试")
        revision = result["revision"]
        self.assertEqual(revision.model_id, "mdl_tgt")
        row = self.catalog.query("SELECT meta_json, spec_json FROM model_revisions WHERE id=?",
                                 (revision.id,))[0]
        meta = json.loads(row["meta_json"])
        provenance = meta["model_copy"]
        self.assertEqual(provenance["source_revision"], "rev_src")
        self.assertEqual(provenance["source_project"], "proj_src")
        self.assertEqual(provenance["target_project"], "proj_tgt")
        self.assertIn("fluid", provenance["copied_fields"])
        new_spec = json.loads(row["spec_json"])
        self.assertEqual(new_spec["fluid"]["name"], "B")
        # target geometry stays its own; source revision untouched
        source_row = self.catalog.query("SELECT spec_json FROM model_revisions WHERE id='rev_src'")[0]
        self.assertEqual(json.loads(source_row["spec_json"]), source_spec())
        # on-disk revision file written by project service
        files = list((Path(self.tmp.name) / "tgt" / "revisions").rglob("r*.json"))
        self.assertTrue(files)

    def test_mapping_required_for_materials(self):
        with self.assertRaises(ValueError):
            copy_revision(self.catalog, "rev_src", "proj_tgt", ["materials"])
        count = self.catalog.query(
            "SELECT COUNT(*) c FROM model_revisions WHERE model_id='mdl_tgt'")[0]["c"]
        self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()


class TemplateTests(unittest.TestCase):
    def test_category_payload_filters_fields(self):
        spec = source_spec()
        fluids = template_payload(spec, "model-fluids")
        self.assertIn("fluid", fluids)
        self.assertNotIn("materials", fluids)
        self.assertNotIn("ct_source", fluids)
        minerals = template_payload(spec, "model-minerals")
        self.assertIn("minerals", minerals)
        self.assertNotIn("fluid", minerals)
        full = template_payload(spec, "model")
        self.assertIn("materials", full)

    def test_apply_template_keeps_target_identity_and_inventory(self):
        target = target_spec()
        payload = template_payload(source_spec(), "model-minerals")
        merged = apply_template_payload(target, payload)
        self.assertEqual(merged["ct_source"], target["ct_source"])
        self.assertEqual(merged["grid"], target["grid"])
        # inventory of matching minerals stays the target's recomputed value
        self.assertEqual(merged["minerals"][0]["inventory_mol"],
                         target["minerals"][0]["inventory_mol"])
        self.assertEqual(merged["minerals"][0]["role"],
                         source_spec()["minerals"][0]["role"])


class DuplicateModelTests(CopyRevisionTests):
    def test_duplicate_creates_new_model_and_revision(self):
        result = duplicate_revision_as_model(self.catalog, "rev_src", "副本模型")
        self.assertNotEqual(result["model_id"], "mdl_src")
        self.assertEqual(result["revision"].model_id, result["model_id"])
        row = self.catalog.query(
            "SELECT meta_json FROM model_revisions WHERE id=?", (result["revision"].id,))[0]
        provenance = json.loads(row["meta_json"])["model_copy"]
        self.assertEqual(provenance["kind"], "duplicate-model")
        self.assertEqual(provenance["source_revision"], "rev_src")


class DeleteSafetyTests(CopyRevisionTests):
    def test_referenced_revision_is_not_deleted(self):
        self.catalog.execute(
            "INSERT INTO experiments(id,project_id,name,title,spec_json,meta_json,created,updated)"
            " VALUES(?,?,?,?,?,?,?,?)",
            ("exp_ref", "proj_tgt", "ref", "引用测试",
             json.dumps({"model_revision_id": "rev_src"}), "{}", "now", "now"))
        references = revision_references(self.catalog, "rev_src")
        self.assertEqual(references["experiments"], 1)
        result = delete_unreferenced_revision(self.catalog, "rev_src")
        self.assertFalse(result["deleted"])
        self.assertIn("仍被引用", result["reason"])
        rows = self.catalog.query("SELECT id FROM model_revisions WHERE id='rev_src'")
        self.assertTrue(rows)

    def test_unreferenced_revision_can_be_deleted(self):
        result = delete_unreferenced_revision(self.catalog, "rev_src")
        self.assertTrue(result["deleted"])
        self.assertFalse(self.catalog.query(
            "SELECT id FROM model_revisions WHERE id='rev_src'"))


class ConflictTests(CopyRevisionTests):
    def test_conflict_detected_after_newer_revision(self):
        self.catalog.upsert_revision(ModelRevision(
            id="rev_src_2", model_id="mdl_src", name="r0002", title="更新版本",
            revision=2, content_hash="newhash", spec=source_spec(), note="newer"))
        result = revision_conflict(self.catalog, "rev_src", "oldhash")
        self.assertTrue(result["conflict"])
        same = revision_conflict(self.catalog, "rev_src_2", "any")
        self.assertFalse(same["conflict"])


class OverwriteRevisionTests(CopyRevisionTests):
    def test_overwrite_unreferenced_revision_updates_spec_and_file(self):
        new_spec = source_spec()
        new_spec["fluid"] = {"name": "NEW", "unit": "mol/L", "composition": {"Na": 2.0}}
        result = overwrite_revision(self.catalog, "rev_src", new_spec, note="覆盖测试")
        self.assertEqual(result["revision_id"], "rev_src")
        row = self.catalog.query(
            "SELECT spec_json, content_hash, note FROM model_revisions WHERE id='rev_src'")[0]
        self.assertEqual(json.loads(row["spec_json"])["fluid"]["name"], "NEW")
        self.assertTrue(row["content_hash"])
        files = list((Path(self.tmp.name) / "src" / "revisions").rglob("r0001.json"))
        self.assertTrue(files)
        self.assertIn("NEW", files[0].read_text(encoding="utf-8"))

    def test_overwrite_referenced_revision_is_refused(self):
        self.catalog.execute(
            "INSERT INTO experiments(id,project_id,name,title,spec_json,meta_json,created,updated)"
            " VALUES(?,?,?,?,?,?,?,?)",
            ("exp_ref2", "proj_tgt", "ref", "引用测试",
             json.dumps({"model_revision_id": "rev_src"}), "{}", "now", "now"))
        with self.assertRaises(ValueError):
            overwrite_revision(self.catalog, "rev_src", source_spec(), note="覆盖")
        row = self.catalog.query("SELECT note FROM model_revisions WHERE id='rev_src'")[0]
        self.assertEqual(row["note"], "源")


class DuplicateAcrossProjectTests(CopyRevisionTests):
    def test_duplicate_into_other_project(self):
        result = duplicate_revision_as_model(
            self.catalog, "rev_src", "跨项目副本", target_project_id="proj_tgt")
        self.assertEqual(result["provenance"]["target_project"], "proj_tgt")
        self.assertEqual(result["provenance"]["source_project"], "proj_src")
        rows = self.catalog.query(
            "SELECT project_id FROM models WHERE id=?", (result["model_id"],))
        self.assertEqual(rows[0]["project_id"], "proj_tgt")
