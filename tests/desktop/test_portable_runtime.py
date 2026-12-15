"""Small independent fixtures for the shared CT driver."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from transport_runtime import adaptive, contract, initial, labels


class PortableRuntime(unittest.TestCase):
    def test_label_provenance_and_geometry(self):
        raw = np.array([9, 7, 9]*9, dtype=np.uint8)
        spec = dict(class_map={'9':'1','7':'2'}, empty_body_slots=['3'],
                    interface_class='1', labels={'sha256':sha256(raw).hexdigest()})
        cfg = dict(classes={'1':{}, '2':{}, '3':{}}, chemistry={'factor':3}, hydraulics={'axis':'x'})
        info, model = labels.label_mapping(raw, cfg['classes'], spec, apply=True)
        self.assertEqual(info['model_counts'], {'1':18, '2':9, '3':0})
        self.assertEqual(list(model[:3]), [1,2,1])
        frame = dict(axis_order='ZYX', length_unit='m', shape_zyx=[3]*3,
                     spacing=[1,2,3], origin=[0]*3, direction=np.eye(3))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'labels'
            raw.tofile(path)
            grid = initial.geometry(frame, path, cfg, spec)
            self.assertEqual(grid['area_m2'], 54)
            self.assertEqual(grid['shape_zyx'], [1,1,1])
            raw[0] = 7
            raw.tofile(path)
            with self.assertRaisesRegex(ValueError, 'Original CT bytes'):
                initial.geometry(frame, path, cfg, spec)

    def test_exact_stage_and_cooldown(self):
        limits = dict(minimum_s=2., maximum_s=10.)
        self.assertEqual(adaptive.aligned_stage_end(8.,10.,4.,limits), 10.)
        with self.assertRaises(ValueError):
            adaptive.aligned_stage_end(9.,10.,4.,limits)
        self.assertTrue(adaptive.blocked_for({2.:0.}, 2.,39.))
        self.assertFalse(adaptive.blocked_for({2.:0.}, 2.,40.))

    def test_absent_and_corrupt_qualification(self):
        with TemporaryDirectory() as tmp, patch.object(contract,'INPUTS',Path(tmp)), \
                patch.object(contract,'CONTRACT',Path(tmp)/'contract.json'):
            with self.assertRaisesRegex(ValueError, 'independent qualification'):
                contract.checked_contract()
            contract.CONTRACT.write_text('{}')
            (Path(tmp)/'contract.sha256').write_text('0'*64)
            with self.assertRaisesRegex(ValueError, 'qualification changed'):
                contract.checked_contract()
