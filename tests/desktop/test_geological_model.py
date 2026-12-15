"""Navigation from a prepared rock to a registered history on a disposable catalogue."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.geological_model import preparation, registered_model
from frreact_desktop.core.object_model import Model, ModelRevision, Project


class GeologicalViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.catalog = Catalog(self.root/"local.sqlite")
        self.addCleanup(self.catalog.close)
        self.catalog.upsert_project(Project(id="sample",name="rock"))
        self.catalog.upsert_project(Project(id="old",name="previous",kind="archive"))
        self.catalog.upsert_model(Model(id="model",name="M",project_id="sample"))
        feeds = {k:dict(id=k+"1",temperature_C=300,pressure_Pa=2e7,raw_sha256=k) for k in "GWN"}
        record = dict(sample="rock",fluids=feeds)
        self.input = self.root/"input.json"
        self.input.write_text(json.dumps(record))
        self.spec = dict(pre_equilibrium=True,
                         comparison_input=dict(path=str(self.input),sha256=sha256(self.input.read_bytes()).hexdigest()),
                         ct_source=dict(native_shape_zyx=[2,3,4],coordinate_frame=dict(spacing_m_xyz=[.1,.2,.3])),
                         grid=dict(nx=4,ny=3,nz=2),minerals=[dict(name="Quartz")],materials=[],
                         database_id="db",pressure_Pa=2e7,boundary=dict(inlet="x-",outlet="x+",inlet_flow_m3_s=.36),
                         stages=[dict(fluid=k+"1",temperature_C=300,duration_s=t*31557600,prepared_solution_sha256=k)
                                 for k,t in zip("GWN",(100,500,100))])
        self.catalog.upsert_revision(ModelRevision(id="rev",model_id="model",name="r2",spec=self.spec))

    def context(self):
        from frreact_desktop.ui.context import AppContext
        with patch("frreact_desktop.paths.PROJECTS_DIR",self.root/"projects"):
            ctx = AppContext(self.catalog)
        ctx.set_project("sample")
        return ctx

    def test_draft_and_matrix(self):
        from frreact_desktop.ui.experiment_designer import ExperimentDesignerPage
        page = ExperimentDesignerPage(self.context())
        self.addCleanup(page.close)
        view = page.registered
        self.assertTrue(page.matrix.isHidden())
        self.assertIsNone(view.run_id)
        self.assertEqual([view.table.item(i,3).text() for i in range(3)],["100 年","600 年","700 年"])
        self.assertTrue(all(view.table.item(i,4).text()=="—" for i in range(3)))
        self.assertIn("1 m/s",view.detail.toPlainText())
        self.assertTrue(view.actions["run"].isHidden())
        page.mode.setCurrentIndex(1)
        self.assertTrue(view.isHidden())
        page.select_revision("rev")
        self.assertFalse(view.isHidden())
        from PySide6.QtTest import QSignalSpy
        changed = QSignalSpy(view.table.currentCellChanged)
        view._mode("other", "id")
        self.assertEqual(changed.count(), 0)
        self.assertIsNone(view.field_id)
        self.assertEqual(view.table.rowCount(),0)

    def test_provenance_and_recipe(self):
        self.assertEqual(preparation(self.spec)["sample"],"rock")
        self.spec["stages"][0]["prepared_solution_sha256"]="changed"
        with self.assertRaisesRegex(ValueError,"流体"):
            preparation(self.spec)
        self.input.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,"校验"):
            preparation(self.spec)

    def test_foreign_initial_state(self):
        spec = dict(a0=self.spec["comparison_input"])
        run = dict(params_json=json.dumps(dict(physical_plan={},live={"a0":"one"})))
        with patch("frreact_desktop.core.geological_model.checked_record",return_value={"checkpoint":"two"}), \
                self.assertRaisesRegex(ValueError,"初态"):
            registered_model(spec,run)

    def test_active_and_archived_projects(self):
        from frreact_desktop.ui.welcome import WelcomePage
        from frreact_desktop.ui.project_explorer import ProjectExplorer
        from PySide6.QtCore import Qt
        ctx = self.context()
        welcome = WelcomePage(ctx)
        sidebar = ProjectExplorer(ctx)
        self.addCleanup(welcome.close)
        self.addCleanup(sidebar.close)
        tree = sidebar.tree
        self.assertEqual(welcome.cards["projects"].value.text(),str(tree.topLevelItem(0).childCount()))
        self.assertEqual(tree.topLevelItem(1).childCount(),1)
        self.assertIn("1",welcome.archives.text())
        item = tree.topLevelItem(1).child(0)
        self.assertEqual(item.data(0,Qt.UserRole),("archive_project","old"))
        with patch.object(ctx,"open_tab") as opened:
            sidebar._on_double_click(item,0)
            opened.assert_called_once_with("results",{"archive_id":"old"})
        self.assertEqual(self.catalog.scalar("SELECT count(*) FROM runs"),0)

    def test_geological_revision_never_shows_a_previous_sample_on_error(self):
        from frreact_desktop.ui.model_builder import ModelBuilderPage
        ctx = self.context()
        self.catalog.execute("INSERT INTO runs(id,model_revision_id,database_id,meta_json,project_id) "
                             "VALUES ('run','rev','db',?, 'sample')",(json.dumps({"campaign_role":"geohistory"}),))
        with patch("frreact_desktop.ui.geological_model.registered_model",side_effect=ValueError("初态不一致")):
            editor = ModelBuilderPage(ctx)
        self.addCleanup(editor.close)
        self.assertEqual(editor.geological.count(),0)
        self.assertTrue(editor.tabs.isHidden())
        self.assertTrue(editor.new_revision_button.isHidden())
        self.assertIn("初态不一致",editor.validation.text())
        editor.revision_combo.setCurrentIndex(0)
        self.assertFalse(editor.tabs.isHidden())
        self.assertTrue(editor.geological.isHidden())
