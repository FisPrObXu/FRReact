"""Compute slot, pause intent and reliable parent lookup."""
from transport_runtime.contract import ROOT, CONTROL, now
from project_results.store import _write_json

QUEUE = CONTROL/'queue.json'
PAUSE = CONTROL/'pause-after-commit'
SLOT = ROOT/'research/projects/v250_native_compute'

def head(folder):
    p=folder/'checkpoints/HEAD.json'
    if not p.exists():
        return 0.,None
    from geochemistry.v250.runtime_checkpoint import RollingStore
    # A damaged generation must not hide an intact predecessor from the native runner.
    point,failures=RollingStore(p.parent).recover()
    if failures:
        _write_json(folder/'recovery-damage.json',dict(at=now(),failures=failures,selected=point.manifest['id']))
    return point.manifest['clock_s'],point.manifest['id']



