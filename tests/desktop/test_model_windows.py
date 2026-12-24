"""Independent model-editor windows: identity, read-only mode, layout, restore."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("FRREACT_DESKTOP_HOME", str(ROOT))
os.environ.setdefault("FRREACT_EXTERNAL_STORES", "")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(ROOT))

from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QMessageBox

from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.object_model import Model, ModelRevision, Project, sha256_file
from frreact_desktop.core.production_runner import NativeWindowRunner, NativeWindowSpec
from frreact_desktop.core.project_service import research_model_spec
from frreact_desktop.ui.context import AppContext
from frreact_desktop.ui.model_windows import ModelWindowManager
from frreact_desktop.ui.native_window import NativeWindowDialog

APP = QApplication.instance() or QApplication([])


class ModelWindowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="frreact-model-windows-")
        root = Path(self.tmp.name)
        self.catalog = Catalog(root / "catalog.sqlite")
        for project_id, name in (("proj_a", "项目 A"), ("proj_b", "项目 B")):
            project_root = root / project_id
            project_root.mkdir()
            self.catalog.upsert_project(Project(
                id=project_id, name=project_id, title=name, kind="research",
                store_path=str(project_root)))
            self.catalog.upsert_model(Model(id=f"mdl_{project_id}",
                                            project_id=project_id, name="m"))
            for index in (1, 2):
                spec = research_model_spec(f"{name} 模型 r{index:04d}")
                self.catalog.upsert_revision(ModelRevision(
                    id=f"rev_{project_id}_{index}", model_id=f"mdl_{project_id}",
                    name=f"r{index:04d}", title=f"{name} 版本 {index}", revision=index,
                    spec=spec, note="test"))
        self.context = AppContext(self.catalog)
        self.context.model_windows = ModelWindowManager(self.context)
        self.manager = self.context.model_windows
        self.manager.state_path = root / "model_windows.json"

    def tearDown(self):
        self.manager.close_all()
        self.context = None
        self.catalog = None
        self.tmp.cleanup()

    def test_close_session_respects_unsaved_editor(self):
        win = self.manager.open("proj_a", "rev_proj_a_1")
        with patch.object(win.page,"is_dirty",return_value=True), patch.object(
                QMessageBox,"question",return_value=QMessageBox.No):
            self.assertFalse(self.manager.close_session())
        self.assertTrue(win.isVisible())
        self.assertTrue(self.manager.close_session())
        self.assertFalse(self.manager.windows)
        self.assertEqual(self.manager.restore(),1)
        self.assertEqual(self.manager.windows[0].page.revision_combo.currentData(),"rev_proj_a_1")

    def test_four_windows_are_independent(self):
        windows = [
            self.manager.open("proj_a", "rev_proj_a_1"),
            self.manager.open("proj_a", "rev_proj_a_2"),
            self.manager.open("proj_b", "rev_proj_b_2"),
            self.manager.open("proj_b", "", read_only=True, blank_draft=True),
        ]
        self.assertEqual(len(self.manager.windows), 4)
        identities = {window.project_id for window in windows}
        self.assertEqual(identities, {"proj_a", "proj_b"})
        self.assertIn("项目 A", windows[0].windowTitle())
        self.assertIn("项目 B", windows[2].windowTitle())
        # revision selection stays per window
        self.assertEqual(windows[0].page.revision_combo.currentData(), "rev_proj_a_1")
        self.assertEqual(windows[1].page.revision_combo.currentData(), "rev_proj_a_2")
        self.assertEqual(windows[2].page.revision_combo.currentData(), "rev_proj_b_2")
        # read-only window still allows selection/copy but blocks editing/saving
        from PySide6.QtWidgets import QAbstractItemView
        page = windows[3].page
        self.assertTrue(page.read_only)
        self.assertFalse(page.new_revision_button.isEnabled())
        self.assertFalse(page.mineral_add_button.isEnabled())
        self.assertEqual(page.mineral_table.editTriggers(),
                         QAbstractItemView.NoEditTriggers)
        self.assertEqual(page._paste_table_selection(page.mineral_table, "矿物配置"), 0)
        self.assertFalse(page.is_dirty())

    def test_tile_and_state_roundtrip(self):
        self.manager.open("proj_a", "rev_proj_a_1")
        self.manager.open("proj_b", "rev_proj_b_1")
        self.manager.tile_vertical()
        self.manager.tile_horizontal()
        self.manager._save_state()
        payload = self.manager.state_path.read_text(encoding="utf-8")
        self.manager.close_all()
        self.assertEqual(len(self.manager.windows), 0)
        # restore reads the same state file written above
        self.manager.state_path.write_text(payload, encoding="utf-8")
        opened = self.manager.restore()
        self.assertEqual(opened, 2)
        self.assertEqual({w.project_id for w in self.manager.windows}, {"proj_a", "proj_b"})

    def test_missing_model_is_skipped_on_restore(self):
        self.manager.open("proj_a", "rev_proj_a_1")
        self.manager._save_state()
        self.catalog.execute("DELETE FROM model_revisions WHERE id='rev_proj_a_1'")
        self.manager.close_all()
        opened = self.manager.restore()
        self.assertEqual(opened, 0)


    def test_unsaved_close_asks_and_can_be_cancelled(self):
        window = self.manager.open("proj_a", "rev_proj_a_1")
        from PySide6.QtGui import QUndoCommand
        window.page.undo_stack.push(QUndoCommand())  # simulate unsaved edits
        self.assertTrue(window.page.is_dirty())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.No):
            closed = window.close()
        self.assertFalse(closed)
        self.assertTrue(window.isVisible())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            window.close()
        self.assertNotIn(window, self.manager.windows)

    def test_native_window_follows_corrected_ct_package(self):
        root = Path(self.tmp.name)
        project_id = "proj_a"
        previous_package = root / "original" / "A0" / "package"
        package = root / "corrected" / "package"
        label_hash = "c" * 64

        def write(path, value):
            path.write_text(json.dumps(value), encoding="utf-8")

        previous_package.mkdir(parents=True)
        write(previous_package / "package.json", {"model": {"ct_mask_sha256": "a" * 64}})
        write(root / project_id / "project.json", {"storage": {
            "runtime": str(root / "original"),
            "current_structure": {"native_package": str(package), "label_sha256": label_hash,
                                  "revision": "rev_proj_a_1"},
        }})
        spec = research_model_spec()
        spec["ct_source"] = {"label_file_sha256": label_hash}
        self.catalog.upsert_revision(ModelRevision(id="rev_proj_a_1", model_id="mdl_proj_a",
                                                   revision=1, name="r0001", spec=spec))
        context = SimpleNamespace(catalog=self.catalog, current_project_id=project_id)
        environment = dict(ready=True, mpi_launcher="mpiexec", assigned_cores=30,
                           geochemistry=True, geochemistry_error="")
        with patch.object(NativeWindowRunner, "probe_environment", return_value=environment):
            old = NativeWindowSpec(project_id, previous_package, 0.8, 0.8)
            dialog = NativeWindowDialog(context)
            self.addCleanup(dialog.close)
            self.assertFalse(dialog.submit_button.isEnabled())
            self.assertFalse(dialog.queue_button.isEnabled())
            self.assertIn("尚未就绪", dialog.package.currentText())
            self.assertTrue(any("尚未就绪" in item for item in dialog.runner.validate(old)))

            package.mkdir(parents=True)
            head = dict(id="accepted-a0", clock_s=0.8, sha256="state")
            index = dict(model=dict(ct_mask_sha256=label_hash), stages=[head])
            write(package / "package.json", index)
            write(package / "model.json", {"config": {"chemistry": {
                "mineral_order": ["Diaspore"], "equilibrium_phases": ["Diaspore"],
            }}})
            readback = package.parent / "reopened-native.json"
            write(readback, dict(checkpoint=head["id"], clock_s=0.8))
            write(package.parent / "build-receipt.json", dict(labels_sha256=label_hash,
                  package_head=head, cold_readback_sha256=sha256_file(readback)))
            write(package.parent / "progress.json", dict(state="cold-verified", checkpoint=head["id"]))
            db = package / "database.dat"
            db.write_bytes(b"window test database")
            model = json.loads((package / "model.json").read_bytes())
            model["database"] = "window-test"
            write(package / "model.json", model)
            index["model"]["database_sha256"] = sha256_file(db)
            index["files"] = {"database.dat": sha256_file(db), "model.json": sha256_file(package / "model.json")}
            write(package / "package.json",index)
            dialog._refresh_package()
            self.assertTrue(dialog.submit_button.isEnabled())
            self.assertEqual(dialog._spec().package, package)
            self.assertEqual(dialog.runner.validate(dialog._spec()), [])
            self.assertTrue(any("分组不一致" in item for item in dialog.runner.validate(old)))
            run_id = dialog.runner._register_run(dialog._spec(), root / "test-window")
            registered = self.catalog.get_run(run_id)
            self.assertEqual(registered["model_revision_id"], "rev_proj_a_1")
            self.assertEqual(registered["database_id"],"window-test")
            self.assertEqual(registered["database_sha256"],sha256_file(db))
            self.catalog.execute("UPDATE runs SET accepted_s=86400 WHERE id=?",(run_id,))
            self.assertEqual(dialog.runner._register_run(dialog._spec(), root/"test-window"),run_id)
            self.assertEqual(self.catalog.get_run(run_id)["accepted_s"],86400)

            index["model"]["ct_mask_sha256"] = "a" * 64
            write(package / "package.json", index)
            dialog._refresh_package()
            self.assertFalse(dialog.submit_button.isEnabled())
            self.assertIn("校验不一致", dialog.package.currentText())


if __name__ == "__main__":
    unittest.main()
