"""Publish one pair of committed states in a single directory rename."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from transport_runtime.advance import publish_transition
from geochemistry.v250 import interface_checkpoint
from geochemistry.v250.runtime_checkpoint import _write_bytes, _fsync_dir, json_bytes
def publish_saved_transition(data, start, end, destination, *, locator=None, rebuild_steady=False):
    model = end.manifest['metadata']['model']
    clock = [start.manifest['clock_s'],end.manifest['clock_s']]
    if not any([window['start_s'],window['end_s']]==clock for window in data['stage_windows']):
        raise ValueError('The accepted transition does not match the registered physical schedule')
    states = [interface_checkpoint.read(row,row.manifest['metadata']['model']) for row in (start,end)]
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.interface-results-',dir=destination.parent) as volume:
        staged = Path(volume)/'result'
        staged.mkdir()
        report = publish_transition(data,model,*states,interface_checkpoint.applied_faces(end),clock,
            [row.manifest['id'] for row in (start,end)],staged,
            reaction_fields=interface_checkpoint.reaction_diagnostics(end),rebuild_steady=rebuild_steady)
        if locator is not None:
            report['archive_index'] = str(locator)
        with (staged/'fields.npz').open('r+b') as stream:
            os.fsync(stream.fileno())
        receipt = Path(volume)/'receipt.json'
        _write_bytes(receipt,json_bytes(report))
        receipt.replace(staged/'result.json')
        _fsync_dir(staged)
        staged.rename(destination)
        _fsync_dir(destination.parent)
    return report



