"""Scientific identity and XYZ orientation of desktop results across accepted commits."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import numpy as np

from frreact_core.geochemistry.v250.runtime_checkpoint import RollingStore
from frreact_desktop import paths
from frreact_desktop.core.accepted_fields import inherited_field_source, register_accepted_fields
from frreact_desktop.core.analysis import reader_for
from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.discovery import DiscoveryService
from frreact_desktop.core.object_model import Project


class AcceptedFieldsTests(unittest.TestCase):
    def test_empty_capacity_slot_preserves_native_components(self):
        from frreact_desktop.core.accepted_fields import _variables
        model = dict(classes=list("12345"), phases=[], components=[])
        mapping = dict(source_to_model=dict(zip("1234", "1245")), empty_body_slots=["3"],
                       model_counts={"3": 0})
        views = _variables(model, extended=True, mapping=mapping)
        self.assertNotIn("class_3_K_m2", views)
        self.assertIn("CT 标签 3", views["class_4_K_m2"]["label"])
        self.assertEqual(views["class_5_K_m2"]["component"], 4)
        for bad in (dict(empty_body_slots=[]), dict(model_counts={"3":1}),
                    dict(source_to_model=dict(zip("1234", "1235")))):
            with self.assertRaises(ValueError):
                _variables(model, extended=True, mapping=mapping | bad)

    def test_throat_volume_split(self):
        from frreact_core.geochemistry.v250.ct_throats import capacity_digest
        from frreact_desktop.core.accepted_fields import _throat_fields
        cap = np.array([3., 5.])
        model = dict(ct_throat=dict(capacity_sha256=capacity_digest(cap), molar_volume_m3=[1., 2.]))
        deposited = np.array([[1., 0.], [1., 2.]])
        stock = deposited + 1
        target = np.array([3., 0.])
        pore = np.array([5., 2.])
        def split(c=cap, s=deposited, total=stock, local=target):
            return _throat_fields(model, c, s, total, local, pore, (2, 1, 1))
        result = split()
        for key, expected in [('pore_chamber_m3', [3., 2.]), ('throat_filled_m3', [1., 5.]),
                              ('throat_free_m3', [2., 0.])]:
            np.testing.assert_array_equal(result[key], np.array(expected).reshape(2, 1, 1))
        for args in [dict(c=cap[::-1]), dict(s=stock), dict(total=deposited/2), dict(local=target*0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                split(**args)

    def test_derived_face_orientation_and_absent_exterior(self):
        from frreact_desktop.core.fields import FieldReader,FieldSetInfo
        with TemporaryDirectory() as folder:
            path=Path(folder)/'stages.npz'
            shape=(4,3,2)
            items={}
            views={}
            for axis,name in enumerate('xyz'):
                dims=list(shape)
                dims[axis]-=1
                items[name]=np.arange(np.prod(dims)).reshape(dims).swapaxes(0,2)
                views[name]=dict(member=name,positive_face=name)
            np.savez(path,**items)
            reader=FieldReader(path,FieldSetInfo(str(path),'npz',shape,None,None,list(views),npz_views=views))
            for axis,name in enumerate('xyz'):
                f=reader.raw(name)
                self.assertEqual(f.shape,shape)
                self.assertTrue(np.isnan(f.take(-1,axis=axis)).all())
                np.testing.assert_array_equal(f.take(range(shape[axis]-1),axis=axis),items[name].swapaxes(0,2))
            views['x']['positive_face']='y'
            with self.assertRaises(ValueError):
                FieldReader(path,reader.info).raw('x')

    def test_replay_finds_parent_in_a_matched_production_archive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root/"comparisons/sources/1900800/SyntheticTest/H-HMS"
            checkpoint = "ab"*16
            manifest = archive/"states"/checkpoint/"manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text('{"clock_s":1555200}')
            fingerprint = sha256(manifest.read_bytes()).hexdigest()
            receipt = archive/"source.json"
            receipt.write_text(json.dumps(dict(parent=checkpoint, sample="SyntheticTest", branch="H-HMS",
                interval_s=[1555200,1900800], parent_manifest_sha256=fingerprint)))
            row = dict(sample="SyntheticTest",branch="H-HMS",accepted_clock_s=1555200,
                migration_parent=dict(backend="PETSc",checkpoint=checkpoint,elapsed_s=1555200,
                    receipt_sha256=sha256(receipt.read_bytes()).hexdigest()))
            inherited = inherited_field_source(root,row)
            self.assertEqual(inherited,dict(id=checkpoint,sha256=fingerprint,
                store=str(archive/"states"),backend="PETSc"))
            manifest.write_text("{}")
            with self.assertRaisesRegex(ValueError,"迁移父态清单"):
                inherited_field_source(root,row)

    def test_routed_water_axes_and_immutable_commits(self):
        with TemporaryDirectory() as directory, patch.object(paths, "CACHE_DIR", Path(directory)/"cache"):
            root = Path(directory)
            catalog = Catalog(root/"gui.sqlite")
            self.addCleanup(catalog.close)
            shape = (2, 3, 4)
            model = dict(phases=["Quartz"], components=["Ca"], classes=["1", "2"],
                         database_sha256="b"*64, ct_mask_sha256="c"*64)
            grid = dict(factor=2, native_coordinates=dict(origin=[0,0,0], spacing=[1,2,3],
                        direction=np.eye(3).tolist()))
            package = dict(path=root/"package", sha="a"*64, model=model, bulk=np.ones(shape)*4,
                           grid=grid, database_sha256=model["database_sha256"])
            store = RollingStore(root/"checkpoints")
            records = []
            for i in range(24):
                row = dict(cell=i, pressure_Pa=10+i, class_pore_m3=[.5,1.5],
                           class_stock_mol=[[i],[1]], mobile_owner=i//2)
                if i%2 == 0:
                    row["mobile"] = [1, 1, [100+i]]
                records.append(row)
            store.commit(shape=shape, clock_s=0, metadata=dict(model=model), cells=records, artifacts={})
            ref = json.loads(store.head.read_bytes())[0]
            plan = dict(parent=dict(checkpoint=ref["id"], checkpoint_sha256=ref["sha256"], clock_s=0))
            register_accepted_fields(catalog,"run",plan,package,store.root,None,0)
            original, = catalog.field_sets("run")
            self.assertIn("A0 初态", original["title"])
            reader = reader_for(catalog, original["id"])
            self.assertEqual(reader.raw("end_water_pressure_Pa").shape, (4,3,2))
            self.assertEqual(reader.raw("mobile_Ca_mol_L")[3,2,1], 122)
            self.assertEqual(reader.raw("mineral_Quartz_stock_mol")[3,2,1], 24)
            self.assertEqual(reader.info.origin, (.5,1.,1.5))
            from frreact_desktop.core.analysis import profile, export_vti
            from frreact_desktop.core.fields import FieldReader, inspect_field_set
            key="end_water_pressure_Pa"
            for dim,axis in enumerate("xyz"):
                line=profile(catalog,original["id"],key,axis)
                expected=reader.raw(key).mean(axis=tuple(i for i in range(3) if i!=dim))
                np.testing.assert_array_equal(line.arrays["y"],expected)
                np.testing.assert_array_equal(line.arrays["x"],reader.cell_centres()[dim])
                self.assertEqual(line.arrays["x"][0],reader.info.origin[dim])
            output=export_vti(catalog,original["id"],key,root/"test.vti")
            info=inspect_field_set(output)
            self.assertTrue(info.point_data)
            self.assertEqual(info.shape,(4,3,2))
            self.assertEqual(info.origin,reader.info.origin)
            self.assertEqual(info.direction,reader.info.direction)
            np.testing.assert_array_equal(FieldReader(str(output),info).raw(key),reader.raw(key))
            records[-1]["class_stock_mol"][0] = [99]
            store.commit(shape=shape, clock_s=86400, parent=ref["id"], metadata=dict(model=model),
                         cells=records, artifacts={})
            latest = json.loads(store.head.read_bytes())[0]
            register_accepted_fields(catalog,"run",plan,package,store.root,latest,86400)
            register_accepted_fields(catalog,"run",plan,package,store.root,latest,86400)
            current, previous = catalog.field_sets("run")
            self.assertEqual(previous["id"], original["id"])
            self.assertEqual(reader_for(catalog,current["id"]).raw("mineral_Quartz_stock_mol")[3,2,1],100)
            self.assertEqual(reader_for(catalog,previous["id"]).raw("mineral_Quartz_stock_mol")[3,2,1],24)

    def test_unowned_import_keeps_identity_and_moves_when_source_is_known(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = Catalog(root/"gui.sqlite")
            self.addCleanup(catalog.close)
            source = root/"run_manifest.json"
            source.write_text(json.dumps(dict(run_id="external-1", status="COMPLETED")))
            service = DiscoveryService(catalog)
            identifier = service.import_run_dir(root,"",None,None)
            run = catalog.get_run(identifier)
            self.assertEqual(catalog.get_project(run["project_id"])["title"], "临时项目")
            self.assertFalse(run["database_sha256"])
            source.write_text(json.dumps(dict(run_id="external-1", database_id="declared",
                                              database_sha256="d"*64, accepted_s=86400, status="COMPLETED")))
            self.assertEqual(service.import_run_dir(root,"",None,None), identifier)
            updated = catalog.get_run(identifier)
            self.assertEqual((updated["database_id"],updated["database_sha256"],updated["accepted_s"]),
                             ("declared","d"*64,86400))
            catalog.set_overlay(identifier,favorite=True)
            catalog.upsert_project(Project(id="owner",name="owner"))
            self.assertEqual(service.import_run_dir(root,"owner",None,None), identifier)
            moved, = catalog.list_runs(project_id="owner")
            self.assertEqual(moved["favorite"],1)
