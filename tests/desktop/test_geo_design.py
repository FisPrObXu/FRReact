"""Manual G/W/N authoring on a disposable project, without the production queue."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from frreact_desktop.core import geo_design, geo_request
from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.object_model import Model, Sample
from frreact_desktop.core.project_service import ProjectService, research_model_spec


class CreateDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cat = Catalog(self.root/"catalog.sqlite")
        self.addCleanup(self.cat.close)
        for key,value in (("frreact_desktop.paths.PROJECTS_DIR",self.root/"research"),
                          ("frreact_desktop.core.geo_request.STUDY",self.root)):
            change = patch(key,value)
            change.start()
            self.addCleanup(change.stop)
        self.service = ProjectService(self.cat)
        self.project = self.service.create_project("rock")
        path = self.root/"ct.zip"
        path.write_bytes(b"test")
        sample = Sample(id="s",name="rock",project_id=self.project.id,source_path=str(path))
        self.cat.upsert_sample(sample)
        self.cat.upsert_model(Model(id="m",name="model",project_id=self.project.id,sample_id="s"))
        self.spec = research_model_spec("baseline")
        self.spec["ct_source"] = dict(sample_id="s",structure_status="verified",archive_sha256="ct",
            class_voxel_counts={str(k):k for k in range(1,5)},roi_id="roi_test")
        self.rev = self.service.create_revision(self.project.id,"m",self.spec)
        self.source = geo_design.request(self.service,self.project.id,self.rev.id)
        self.codes = {"1":"1","2":"2","3":"4","4":"5"}

    def inputs(self):
        self.source["codes"] = self.codes.copy()
        folder = self.root/"specimens/rock"
        folder.mkdir(parents=True)
        feeds = {k:dict(id=k,raw_sha256=k,temperature_C=300,pressure_Pa=2e7) for k in "GWN"}
        data = dict(sample="rock",fluids=feeds,initialization=dict(class_map=self.codes))
        path = folder/"comparison-input.json"
        path.write_bytes(geo_request.encode(data))
        spec = dict(self.spec,pre_equilibrium=True,pressure_Pa=2e7,
                    comparison_input=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                    stages=[dict(fluid=k,temperature_C=300,duration_s=n*31557600,prepared_solution_sha256=k)
                            for k,n in zip("GWN",(100,500,100))])
        raw = geo_request.encode(spec)
        (folder/"desktop-spec.json").write_bytes(raw)
        return dict(sample="rock",digest=hashlib.sha256(raw).hexdigest())

    def test_different_material_per_region(self):
        from frreact_desktop.ui.geo_design import CreateHistory
        d = CreateHistory(self.service,self.source)
        self.addCleanup(d.close)
        self.assertFalse(d.save.isEnabled())
        for k,v in self.codes.items():
            box = d.boxes[k]
            box.setCurrentIndex(box.findData(v))
        self.assertTrue(d.save.isEnabled())
        d.boxes["2"].setCurrentIndex(d.boxes["2"].findData("1"))
        self.assertFalse(d.save.isEnabled())
        d.reject()
        self.assertEqual(len(self.service.list_revisions(self.project.id)),1)

    def test_create_once_no_submit(self):
        data = self.inputs()
        with patch.object(geo_request,"submit",side_effect=AssertionError):
            a = geo_design.save_revision(self.service,self.source,data)
            b = geo_design.save_revision(self.service,self.source,data)
        self.assertEqual(a,b)
        self.assertEqual(len(self.service.list_revisions(self.project.id)),2)
        self.assertEqual(self.service.model_spec(self.rev.id),self.spec)
        self.assertFalse((self.root/"specimens/intake").exists())

    def test_changed_assignment_or_digest(self):
        data = self.inputs()
        with self.assertRaises(ValueError):
            geo_design.save_revision(self.service,self.source,dict(data,digest="wrong"))
        self.source["codes"].update({"3":"5","4":"4"})
        with self.assertRaises(ValueError):
            geo_design.save_revision(self.service,self.source,data)
        self.assertEqual(len(self.service.list_revisions(self.project.id)),1)

    def test_preserve_user_model(self):
        data = self.inputs()
        edited = self.service.create_revision(self.project.id,"m",dict(self.spec,name="draft"))
        with self.assertRaises(ValueError):
            geo_design.save_revision(self.service,self.source,data)
        self.assertEqual(self.service.latest_revision(self.project.id)["id"],edited.id)
