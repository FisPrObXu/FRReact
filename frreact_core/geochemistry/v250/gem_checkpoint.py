"""GEMS3K DBR payloads in FRReact's logical RollingStore cell stream.

The outer controller owns the clock, boundary, shared solids and acceptance.
Only the chemistry payload is encoded here. No rank numbers enter the format.
"""
from copy import deepcopy
from .gem_node import domain_key
from .gem_system import GEMS, fingerprint, require


class GemCheckpointCodec:
    def __init__(self, node, revision_sha256, *, scope):
        require(scope in ("template", "chemistry"), "未知的化学存档用途")
        require(isinstance(revision_sha256, str) and len(revision_sha256)==64
                and set(revision_sha256)<=set("0123456789abcdef"), "模型修订摘要无效")
        require(node.identity["chemistry_engine"] == GEMS and "phase_map_sha256" in node.identity,
                "缺少实载引擎或端元映射")
        self.node = node
        self._header = dict(schema="frreact.gem-domains/1", scope=scope,
                            revision_sha256=revision_sha256, runtime=deepcopy(node.identity))
        self._digest = fingerprint(self._header)

    def model(self, model):
        """Add the native signature once to the immutable outer model."""
        require("gem_domains" not in model and model.get("chemistry_engine") == GEMS,
                "检查点的化学引擎标识冲突")
        return dict(model, gem_domains=deepcopy(self._header))

    def pack(self, row, snapshots, *, film):
        """Embed each domain once without duplicating the run-wide species axis."""
        cell = row["cell"]
        domain_key(cell, "mobile")
        require("gem_domains" not in row and type(film) is bool and
                set(snapshots) == ({"mobile","film"} if film else {"mobile"}),
                "同格水域缺失、重复或与布局不符")
        domains = {}
        for domain, snapshot in snapshots.items():
            data = self.node.validate_snapshot(snapshot, cell, domain)
            domains[domain] = dict(dbr=deepcopy(data), sha256=snapshot["sha256"])
        return dict(row, gem_domains=dict(header_sha256=self._digest, states=domains))

    def unpack(self, row, *, film):
        """Validate every domain before any TNode mutation."""
        cell = row["cell"]
        domain_key(cell, "mobile")
        payload = row.get("gem_domains", {})
        require(isinstance(payload,dict) and payload.get("header_sha256")==self._digest,
                "节点与模型摘要不符")
        states = payload.get("states")
        require(type(film) is bool and isinstance(states,dict) and set(states)==(
            {"mobile","film"} if film else {"mobile"}), "存档水域与物理布局不符")
        out = {}
        for domain, state in states.items():
            snap = dict(payload=dict(schema="frreact.gem-node/1", cell=cell, domain=domain,
                                     identity=deepcopy(self._header["runtime"]), dbr=state["dbr"]),
                        sha256=state["sha256"])
            self.node.validate_snapshot(snap, cell, domain)
            out[domain] = snap
        return out

    def read(self, checkpoint, start, stop, *, film_cells):
        """Restore a contiguous physical rank's range in global z,y,x order."""
        model = checkpoint.manifest["metadata"]["model"]
        require(model.get("chemistry_engine")==GEMS and
                fingerprint(model.get("gem_domains"))==self._digest,
                "模型修订、存档用途或运行时身份不符")
        films = set(film_cells)
        require(all(type(i) is int and 0 <= i < checkpoint.cells for i in films),
                "膜水布局越界")
        for row in checkpoint.read_cells(start,stop):
            cell = row["cell"]
            snapshots = self.unpack(row,film=cell in films)
            yield cell, snapshots

    def verify_native(self, checkpoint, start, stop, *, film_cells):
        """Cold import and re-export each DBR, preserving the working TNode."""
        current = self.node.dump()
        count = 0
        try:
            for cell, snapshots in self.read(checkpoint,start,stop,film_cells=film_cells):
                for domain, snapshot in snapshots.items():
                    self.node.restore(snapshot,cell,domain)
                    require(self.node.snapshot(cell,domain)==snapshot, "原生 DBR 读回发生变化")
                    count += 1
        finally:
            self.node.load(current)
        return count
