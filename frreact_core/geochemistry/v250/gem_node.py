"""Rank-local native interface. The only call to the minimizer is in solve()."""
import ctypes as C
from contextlib import AbstractContextManager
from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path

from . import gem_numerics as controls
from .gem_system import GEMS, ROLES, check_node, digest, fingerprint, parse, require, verified


def domain_key(cell, domain):
    require(type(cell) is int and cell >= 0 and domain in ("mobile","film"),
            "需要非负的逻辑格编号和明确的水域")
    return cell, domain


def ipm_controls(system, native_defaults):
    """Effective stopping rules for a registered system, independent of its digest."""
    profile = os.getenv("FRREACT_GEMS_IPM", "native-defaults")
    require(profile in ("historical", "native-defaults", "native-example"), "Unknown GEMS IPM profile")
    if native_defaults and profile != "historical":
        dk = 1.e-4 if profile == "native-example" else controls.GEMS_NATIVE_DK
        return dict(DHB=max(system["DHB"], controls.GEMS_NATIVE_DHB), DK=max(system["DK"], dk))
    return dict(DHB=system["DHB"], DK=system["DK"])


def runtime_path():
    name = os.getenv("FRREACT_GEMS3K_BRIDGE")
    if not name or not Path(name).is_file():
        raise RuntimeError("未安装 GEMS3K 桥接库，请设置 FRREACT_GEMS3K_BRIDGE")
    return Path(name).resolve()


def _native(path):
    lib = C.CDLL(str(path))
    ptr, text = C.c_void_p, C.c_char_p
    args = {
        "open": [text, text, text, C.POINTER(ptr)],
        "axis": [ptr, C.c_int, C.c_long, C.POINTER(text)],
        "info": [ptr, C.POINTER(C.c_long), C.POINTER(C.c_double)],
        "load": [ptr, text], "dump": [ptr, C.POINTER(text)],
        "solve": [ptr, C.c_int, C.POINTER(C.c_long)],
        "close": [ptr], "version": [], "error": [],
    }
    if hasattr(lib, "fr_gem_values"):
        args["values"] = [ptr, C.POINTER(C.c_double), C.c_size_t]
    for name, parameters in args.items():
        fn = getattr(lib, "fr_gem_" + name)
        fn.argtypes = parameters
        fn.restype = (text if name in ("version", "error") else
                      None if name in ("info", "close") else C.c_int)
    return lib


def _loaded_gems():
    # Resolve the actual ELF mapping rather than assuming a sibling of the bridge.
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        if 'libGEMS3K.so' not in line:
            continue
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5]).name.startswith("libGEMS3K.so"):
            paths.add(Path(fields[5]).resolve(strict=True))
    require(len(paths) == 1, "无法唯一识别加载的 GEMS3K 库")
    return paths.pop()


def _binary_key(path):
    s=path.stat()
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns


@lru_cache(maxsize=4)
def _binary_digest(path,key):
    """Only the loaded binaries are shared. Each DCH/IPM/DBR is checked afresh."""
    value=digest(path.read_bytes())
    require(_binary_key(path)==key,'Native library changed while fingerprinting')
    return value


class GemNode(AbstractContextManager):
    """Own exactly one TNode and explicitly reload the requested logical domain."""

    def __init__(self, binding, *, native_defaults=False):
        self.system, data = verified(binding)
        path = runtime_path()
        self.lib = _native(path)
        self.handle = C.c_void_p()
        self.mode = binding["mode"]
        engine=_loaded_gems()
        self.identity = dict(chemistry_engine=GEMS, engine_version=self.lib.fr_gem_version().decode(),
                             engine_sha256=_binary_digest(engine,_binary_key(engine)),
                             bridge_sha256=_binary_digest(path,_binary_key(path)), system_sha256=binding["sha256"],
                             native_threads=1, mode=self.mode)
        self.frozen_controls = dict(DHB=self.system["DHB"], DK=self.system["DK"])
        self.actual_controls = ipm_controls(self.system, native_defaults)
        if self.actual_controls != self.frozen_controls:
            # Use an in-memory copy. Registered files, hashes and archives remain untouched.
            doc = json.loads(data["ipm"])
            for key, value in self.actual_controls.items():
                doc[0]["ipm"]["pa_" + key] = value
            data = dict(data, ipm=json.dumps(doc, allow_nan=False).encode())
        try:
            self._check(self.lib.fr_gem_open(*(data[k] for k in ROLES), C.byref(self.handle)))
            self.identity.update(self._inspect())
        except BaseException:
            self.close()
            raise

    def _check(self, rc):
        if rc != 0:
            raise RuntimeError(self.lib.fr_gem_error().decode(errors="replace"))

    def _inspect(self):
        sizes = (C.c_long * 3)()
        controls = (C.c_double * 2)()
        self.lib.fr_gem_info(self.handle, sizes, controls)
        require(list(controls) == [self.actual_controls["DHB"], self.actual_controls["DK"]], "实载 IPM 容差不符")
        result = dict(DHB=controls[0], DK=controls[1])
        for i, key in enumerate(("components", "species", "phases")):
            require(sizes[i] == len(self.system[key]), f"实载 {key} 轴长度不符")
            names = []
            for j in range(sizes[i]):
                value = C.c_char_p()
                self._check(self.lib.fr_gem_axis(self.handle, i, j, C.byref(value)))
                names.append(value.value.decode())
            require(names == self.system[key], f"实载 {key} 次序不符")
            result[key] = names
        return result

    def close(self):
        if self.handle:
            self.lib.fr_gem_close(self.handle)
            self.handle = None

    def __exit__(self, *args):
        self.close()

    def dump(self, *, native_text=False):
        require(self.handle, "GEMS3K 已关闭")
        out = C.c_char_p()
        self._check(self.lib.fr_gem_dump(self.handle, C.byref(out)))
        name, node = parse(out.value, "dbr")
        require(name == self.system["name"], "导出的 DBR 体系不符")
        check_node(self.system, node)
        if not native_text and hasattr(self.lib,"fr_gem_values"):
            scalars = "TK P Vs Vi Ms Mi Gs Hs Hi IS pH pe Eh Tm dt".split()
            arrays = "bIC rMB uIC bSP xDC gam dll dul xPH omPH".split()
            if self.system["surface_area"]:
                arrays.append("aPH")
            arrays.extend("vPS mPS xPA amru amrl bPS".split())
            size = len(scalars)+sum(len(node.get(k,())) for k in arrays)
            data = (C.c_double*size)()
            self._check(self.lib.fr_gem_values(self.handle,data,size))
            for i,k in enumerate(scalars):
                if k in node:
                    node[k] = data[i]
            start = len(scalars)
            for k in arrays:
                if k in node:
                    end = start+len(node[k])
                    node[k] = data[start:end]
                    start = end
            check_node(self.system,node)
        return node

    def load(self, node):
        require(self.handle, "GEMS3K 已关闭")
        check_node(self.system, node)
        value = [{"_key": self.system["name"] + "-dbr", "set": self.system["name"], "dbr": node}]
        self._check(self.lib.fr_gem_load(self.handle, json.dumps(value, allow_nan=False).encode()))

    def snapshot(self, logical_cell, domain):
        domain_key(logical_cell, domain)
        payload = dict(schema="frreact.gem-node/1", identity=deepcopy(self.identity),
                       cell=logical_cell, domain=domain, dbr=self.dump())
        return dict(payload=payload, sha256=fingerprint(payload))

    def validate_snapshot(self, record, logical_cell, domain):
        domain_key(logical_cell, domain)
        data = record["payload"]
        allowed = [self.identity, self.identity | self.frozen_controls]
        for dk in (controls.GEMS_NATIVE_DK, 1.e-4):
            allowed.append(self.identity | dict(DHB=max(self.frozen_controls["DHB"], controls.GEMS_NATIVE_DHB),
                                                DK=max(self.frozen_controls["DK"], dk)))
        require(data.get("schema") == "frreact.gem-node/1" and data["identity"] in allowed
                and record.get("sha256") == fingerprint(data)
                and domain_key(data["cell"], data["domain"]) == (logical_cell, domain),
                "原生节点版本、引擎、体系、逻辑格或水域不符")
        check_node(self.system, data["dbr"])
        return data["dbr"]

    def restore(self, record, logical_cell, domain):
        self.load(self.validate_snapshot(record, logical_cell, domain))

    def solve_pair(self, binding, aqueous_trial, phases, previous_mol, free_m3):
        """Add the inherited pair once to the incoming aqueous independent components."""
        from .gem_capacity import solve_pair
        return solve_pair(self, binding, aqueous_trial, phases, previous_mol, free_m3)

    def solve(self, trial, *, same_domain_guess=False):
        """Reapply the full trial before retrying. The caller alone publishes accepted states."""
        warm = self.mode == "SIA" and same_domain_guess
        status = C.c_long()
        self.load(trial)
        rc = self.lib.fr_gem_solve(self.handle, int(warm), C.byref(status))
        first_error = None
        if rc and warm:
            first_error = self.lib.fr_gem_error().decode(errors="replace")
            self.load(trial)
            rc = self.lib.fr_gem_solve(self.handle, 0, C.byref(status))
        self._check(rc)
        return self.dump(), {"status": status.value, "SIA_error": first_error}
