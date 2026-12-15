"""Import a complete CT ZIP with no user-managed digest files."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.ct_archive import InvalidStructurePackage, current_receipt, read_ct_archive
from frreact_desktop.core.ct_package import import_ct_package
from frreact_desktop.core.governance import ComputeService
from frreact_desktop.core.project_service import ProjectService


class CTImportRecords(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root/'sample.zip'

    def write_package(self, *, companions=False, corrupt=False, direction=True):
        coords = dict(origin_m_xyz=[0.,0.,0.], spacing_m_xyz=[1e-6]*3)
        if direction:
            coords['direction'] = [[1,0,0],[0,1,0],[0,0,1]]
        manifest = dict(schema_version='1.3', package_kind='structure_data_package',
                        identity=dict(roi_id='region', project_name='CT'), shape_zyx=[2,2,2],
                        physical_coordinates=coords, array_contract={}, files=[])
        with ZipFile(self.path, 'w') as archive:
            for key in ('roi_gray','roi_mask','rock_phase_labels'):
                raw = bytes([1]*8)
                name = 'arrays/'+key+'.uint8.raw'
                manifest['array_contract'][name] = dict(dtype='uint8', bytes=8,sha256=sha256(raw).hexdigest())
                archive.writestr('sample/'+name, bytes(8) if corrupt and key=='roi_gray' else raw)
            for name in ('roi','evidence','segmentation'):
                archive.writestr('sample/'+name+'.json','{}')
            if companions:
                archive.writestr('sample.SHA256', b'ignored at archive root')
                archive.writestr('sample/checksums.sha256',b'\xffunreadable')
                self.path.with_suffix('.zip.sha256').write_bytes(b'\xffunreadable')
                manifest['files'].append(dict(path='checksums.sha256',bytes=0,sha256='bad'))
            for name in ('manifest','metadata'):
                archive.writestr('sample/'+name+'.json',json.dumps(manifest))

    def test_companions_do_not_affect_import(self):
        for present in (False, True):
            with self.subTest(present=present):
                self.write_package(companions=present)
                receipt = read_ct_archive(self.path).receipt()
                self.assertEqual(receipt['status'],'verified')
                self.assertEqual(receipt['missing_structure'],[])
                self.assertNotIn('.sha256',str(receipt['warnings']))
                self.assertEqual(receipt['checks']['verified_members'],3)

    def test_array_corruption_and_real_coordinate_gaps_remain_visible(self):
        self.write_package(companions=True,corrupt=True)
        with self.assertRaisesRegex(InvalidStructurePackage,'roi_gray'):
            read_ct_archive(self.path)
        self.write_package(direction=False)
        receipt=read_ct_archive(self.path).receipt()
        self.assertEqual(receipt['status'],'partial')
        self.assertEqual(receipt['missing_structure'],['空间方向'])

    def test_old_record_is_resolved_without_rewriting_a_revision(self):
        self.write_package()
        with patch('frreact_desktop.paths.PROJECTS_DIR', self.root/'projects'), \
                patch('frreact_desktop.paths.VAR_DIR', self.root/'var'):
            catalog=Catalog(self.root/'catalog.sqlite')
            self.addCleanup(catalog.close)
            service=ProjectService(catalog)
            project=service.create_project('ct')
            run,field=import_ct_package(catalog,project.id,self.path)
            revision=catalog.get_run(run)['model_revision_id']
            spec=service.model_spec(revision)
            spec['ct_source']['structure_status']='partial'
            old=json.dumps(spec)
            catalog.execute('UPDATE model_revisions SET spec_json=? WHERE id=?',(old,revision))
            meta=json.loads(catalog.get_field_set(field)['meta_json'])
            receipt=meta['structure_import']
            receipt.update(status='partial',missing_structure=['checksums.sha256'],
                           warnings=['缺少 ZIP 外部 .sha256，原件来源需核对','坐标提示'])
            def store():
                catalog.execute('UPDATE field_sets SET meta_json=? WHERE id=?',(json.dumps(meta),field))
            store()
            self.assertEqual(current_receipt(receipt)['warnings'],['坐标提示'])
            self.assertEqual(service.model_spec(revision)['ct_source']['structure_status'],'verified')
            self.assertEqual(ComputeService(catalog).revision(revision)['spec'],service.model_spec(revision))
            self.assertEqual(catalog.scalar('SELECT spec_json FROM model_revisions WHERE id=?',(revision,)),old)
            receipt['missing_structure'].append('原点')
            store()
            self.assertEqual(service.model_spec(revision),spec)
            receipt['missing_structure'].pop()
            receipt['archive_sha256']='0'*64
            store()
            self.assertEqual(service.model_spec(revision),spec)
