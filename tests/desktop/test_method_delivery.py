"""Exercise reviewer input selection without running a new chemistry calculation."""
import json
import os
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from examples.quickstart import petsc_tutorial


class MethodDeliveryTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.here=self.root/'archive/examples/quickstart'
        (self.here/'inputs').mkdir(parents=True)
        self.install=self.root/'installation'
        self.original=self.install/'examples/quickstart/inputs/controlled-a0.zip'
        self.original.parent.mkdir(parents=True)
        for mock in (patch.object(petsc_tutorial,'HERE',self.here),
                     patch.dict(os.environ,FRREACT_RUNTIME_ROOT=str(self.install))):
            mock.start()
            self.addCleanup(mock.stop)
        with ZipFile(self.original,'w') as archive:
            archive.writestr('a0.json',json.dumps(dict(checkpoint='test-only')))
        sig=sha256(self.original.read_bytes()).hexdigest()
        (self.here/'inputs/controlled-a0.zip.sha256').write_text(sig+'  '+self.original.name)
        self.output=self.root/'output'

    def test_local_import_and_readback(self):
        self.assertFalse((self.here/'inputs'/self.original.name).exists())
        self.assertEqual(petsc_tutorial.inputs(self.output),dict(checkpoint='test-only'))
        (self.output/'input/a0.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'another A0'):
            petsc_tutorial.inputs(self.output)

    def test_changed_subject_uses_package_hash(self):
        self.original.write_bytes(b'unrelated')
        self.original.with_suffix('.zip.sha256').write_text(sha256(b'unrelated').hexdigest())
        with self.assertRaisesRegex(ValueError,'fingerprint'):
            petsc_tutorial.inputs(self.output)
        self.assertFalse(self.output.exists())

    def test_unconfigured_installation(self):
        self.original.rename(self.root/'reserved.zip')
        with self.assertRaisesRegex(FileNotFoundError,'FRREACT_RUNTIME_ROOT'):
            petsc_tutorial.inputs(self.output)
        self.assertFalse(self.output.exists())
