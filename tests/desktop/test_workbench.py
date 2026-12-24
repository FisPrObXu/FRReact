"""Colour scales, registered experiments and deletion in an isolated catalogue."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.project_service import ProjectService
from frreact_desktop.core.object_model import Run
from frreact_desktop.core.color_scale import display_scale, tick_format
from frreact_desktop.core.removal import apply, plan, restore


class ColourTests(unittest.TestCase):
    def test_nearly_constant_water(self):
        a = np.linspace(55.50929780739149, 55.50929780744099, 64).reshape((4,4,4))
        old = a.copy()
        for log,delta in ((False,False),(True,False),(False,True)):
            scale = display_scale(a,log,delta=delta)
            ticks = np.linspace(*scale.limits, 5)
            self.assertEqual(5, len({tick_format(*scale.limits) % t for t in ticks}))
            np.testing.assert_array_equal(scale.values,np.log10(a) if log else a-old.min() if delta else a)
        np.testing.assert_array_equal(old,a)

    def test_mask_and_constant(self):
        s = display_scale(np.array([-3,0,1.e-15,np.inf,np.nan,100.]),True)
        self.assertEqual((s.masked,s.limits),(4,(-15.,2.)))
        self.assertTrue((s.values[[0,1,3,4]]<s.limits[0]).all())
        self.assertFalse(display_scale(np.array([-1.,0.]),True).log)
        self.assertTrue(display_scale(np.ones(4),True).constant)
        self.assertIsNone(display_scale(np.array([np.nan]),True).original)


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.where = Path(tmp.name)
        self.cat = Catalog(self.where/"catalog.sqlite")
        self.addCleanup(self.cat.close)
        root = self.where/"projects"
        with patch("frreact_desktop.paths.PROJECTS_DIR",root):
            self.service = ProjectService(self.cat)
        self.project,_ = self.service.create_synthetic_project("test")
        self.root = Path(self.project.store_path)
        self.run = Run(id="run_1",name="history",project_id=self.project.id,
                       kind="synthetic",status="COMPLETED",output_dir=str(self.root/"runs"/"run_1"))
        self.folder = Path(self.run.output_dir)
        self.folder.mkdir()
        (self.folder/"ok").write_text("evidence")
        self.cat.upsert_run(self.run)
        self.cat.execute("INSERT INTO field_sets(id,run_id,meta_json) VALUES('f','run_1','{}')")
        self.cat.execute("INSERT INTO variables(id,field_set_id) VALUES('v','f')")

    def test_run_then_project(self):
        apply(self.service,[plan(self.service,"run",self.run.id)])
        self.assertIsNone(self.cat.get_run(self.run.id))
        self.assertFalse(self.folder.exists())
        self.assertTrue(self.root.exists())
        for table in ("variables","field_sets"):
            self.assertEqual(0,self.cat.scalar("SELECT count(*) FROM "+table))
        self.service.delete_project(self.project.id)
        self.assertFalse(self.root.exists())
        for table in ("samples","models","model_revisions","projects"):
            self.assertEqual(0,self.cat.scalar("SELECT count(*) FROM "+table))

    def test_running_and_parent(self):
        request=plan(self.service,"run",self.run.id)
        for status in ("QUEUED","RUNNING","PAUSED","RESUMABLE"):
            self.run.status=status
            self.cat.upsert_run(self.run)
            with self.assertRaises(ValueError):
                apply(self.service,[request])
            with self.assertRaises(ValueError):
                plan(self.service,"project",self.project.id)
        self.run.status="COMPLETED"
        self.cat.upsert_run(self.run)
        self.cat.upsert_run(Run(id="run_2",name="child",parent_run_id=self.run.id,project_id=self.project.id))
        with self.assertRaises(ValueError):
            plan(self.service,"run",self.run.id)
        self.assertTrue(self.folder.exists())

    def test_symlink_and_sibling(self):
        foreign=self.where/"projects-foreign"/self.root.name
        foreign.parent.mkdir()
        self.root.rename(foreign)
        self.root.symlink_to(foreign,target_is_directory=True)
        self.assertFalse(plan(self.service,"project",self.project.id).owned)
        self.cat.execute("UPDATE projects SET store_path=?",(str(foreign),))
        self.assertFalse(plan(self.service,"project",self.project.id).owned)
        with self.assertRaises(ValueError):
            self.service.delete_project(self.project.id)
        self.assertTrue((foreign/"project.json").exists())

    def test_read_only_rescan_and_restore(self):
        self.run.source="imported"
        self.run.kind="production"
        self.run.meta={"campaign_role":"geohistory"}
        self.cat.upsert_run(self.run)
        self.assertEqual(1,len(self.cat.list_runs(scientific_overview=True)))
        for kind,key in (("run",self.run.id),("project",self.project.id)):
            item=plan(self.service,kind,key)
            self.assertFalse(item.owned)
            apply(self.service,[item])
            self.cat.upsert_run(self.run)
            self.cat.upsert_project(self.project)
            self.assertEqual([],self.cat.list_runs())
            self.assertEqual([],self.cat.all_field_sets())
            self.assertTrue((self.folder/"ok").is_file())
            restore(self.cat,kind,key)
            self.assertEqual(1,len(self.cat.list_runs()))
            self.assertEqual(1,len(self.cat.all_field_sets()))

    def test_rollback_on_error(self):
        with patch.object(self.cat,"audit",side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                apply(self.service,[plan(self.service,"run",self.run.id)])
        self.assertTrue((self.folder/"ok").is_file())
        self.assertIsNotNone(self.cat.get_run(self.run.id))
        self.assertEqual(1,len(self.cat.variables("f")))

    def test_field_reference(self):
        self.cat.execute("INSERT INTO analyses(id,spec_json) VALUES(?,?)",
                         ("analysis",json.dumps({"field_sets":["f"]})))
        with self.assertRaisesRegex(ValueError, "分析方案"):
            plan(self.service,"run",self.run.id)
        self.assertTrue(self.folder.exists())

    def test_cancel(self):
        from frreact_desktop.ui.remove_dialog import confirm_delete
        from types import SimpleNamespace
        ctx=SimpleNamespace(project_service=self.service)
        with patch("frreact_desktop.ui.remove_dialog.QInputDialog.getText",return_value=("delete",False)):
            confirm_delete(None,ctx,"run",[self.run.id])
        self.assertTrue(self.folder.exists())
        self.assertIsNotNone(self.cat.get_run(self.run.id))


class DesignTests(unittest.TestCase):
    def test_cold_current_and_next(self):
        from frreact_desktop.ui.registered_design import stages, YEAR
        spec = dict(fluids={k:dict(id=k+"_recipe",temperature_C=300,pressure_Pa=2e7) for k in "GWN"})
        schedule = [dict(fluid=k,duration_s=n*YEAR) for k,n in zip("GWN",(100,500,100))]
        live = dict(accepted_clock_s=550*YEAR,label="运行中",stage=2,
                    endpoints=[dict(stage=1,cold_verified=True)])
        rows = list(stages(dict(schedule=schedule),live,spec))
        self.assertEqual([r[3] for r in rows],["100 年","600 年","700 年"])
        self.assertEqual([r[4] for r in rows],["100 年","450 年","0 年"])
        self.assertEqual([r[6] for r in rows],["已冷读回","运行中","待接续"])

    def test_history_values_stay_together(self):
        from types import SimpleNamespace
        from frreact_desktop.ui.experiment_designer import ExperimentDesignerPage
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication, QTableWidget, QTableWidgetItem
        app = QApplication.instance() or QApplication([])
        table = QTableWidget(3,3)
        for i,(name,text) in enumerate((("temperature","280,265,300 ； 300,300,300"),
                                        ("fluids","A,MIX1,B ; B,MIX1,A"),("grid","25，50"))):
            check=QTableWidgetItem()
            check.setCheckState(Qt.Checked)
            check.setData(Qt.UserRole,name)
            table.setItem(i,0,check)
            table.setItem(i,2,QTableWidgetItem(text))
        factors = ExperimentDesignerPage._selected_factors(SimpleNamespace(factor_table=table))
        self.assertEqual(factors,dict(temperature=["280,265,300","300,300,300"],
                                      fluids=["A,MIX1,B","B,MIX1,A"],grid=["25","50"]))
        table.close()
