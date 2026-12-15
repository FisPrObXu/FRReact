"""Optional controlled-input reader. The synthetic tutorial uses native_pair.py."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def inputs(output):
    archive = HERE/'inputs/controlled-a0.zip'
    if not archive.is_file():
        install = Path(os.environ.get('FRREACT_RUNTIME_ROOT',HERE.parents[1]))
        archive = install/'examples/quickstart/inputs'/archive.name
    if not archive.is_file():
        raise FileNotFoundError('Set FRREACT_RUNTIME_ROOT to an installation with the controlled tutorial input. For synthetic checks use bin/frreact verify.')
    fingerprint = (HERE/'inputs/controlled-a0.zip.sha256').read_text().split()[0]
    if digest(archive) != fingerprint:
        raise ValueError('Controlled PETSc tutorial archive differs from its recorded fingerprint')
    folder = output/'input'
    with ZipFile(archive) as source:
        expected = source.read('a0.json')
        if not folder.exists():
            if output.exists() and any(output.iterdir()):
                raise ValueError('Choose a new directory for the first tutorial run')
            output.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=output) as scratch:
                target = Path(scratch)/'input'
                source.extractall(target)
                target.rename(folder)
    if (folder/'a0.json').read_bytes() != expected:
        raise ValueError('Existing tutorial inputs belong to another A0')
    return json.loads(expected)


if __name__ == '__main__':
    raise SystemExit('Run examples/quickstart/check_native_pair.py with local dependencies.')
