"""Read-only profile catalogues for additional local GEMBASE libraries.

The MINES module keeps its strict DB19.1 release audit.  This module stages
exact, named profiles from other local GEM-Selektor libraries (SUPCRT ver1998
and PSI/Nagra 2020 main) and reads their binary GEMBASE1 records with the
small, explicit tag difference observed in SUPCRT (icomp tag 4, dcomp tag 5).
It never modifies the source directory and never infers values from names.
"""
from copy import deepcopy
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import struct

from .gem_mines import (HEADER, ENTRY, RECORD, OBJECT, SCHEMA,
                        fields, _compos_inventory, require, digest)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_DIR = ROOT / "reference/GEMSGUI/Resources/DB.default"
MAX_BYTES = 64 * 1024 * 1024

PROFILES = {
    "gems:supcrt1998": dict(
        profile="supcrt1998",
        source_id="gems:supcrt1998",
        title="SUPCRT ver1998 (inorganic core)",
        version_label="SUPCRT ver1998 · GEMS-Selektor",
        branch="inorg",
        branches=("inorg",),
        filter="supcrt",
        files=(
            "compos.supcrt.pco.inorg.ver1998",
            "dcomp.supcrt.inorg.aqueous.ver1998",
            "dcomp.supcrt.inorg.gases.ver1998",
            "dcomp.supcrt.inorg.solids.ver1998",
            "icomp.supcrt.ver1998",
            "phase.supcrt.inorg.ver1998",
            "sdref.supcrt.refs.ver1998",
        ),
        gaps=[
            "仅装入 SUPCRT ver1998 无机核心文件；有机 dcomp.supcrt.organic 未纳入。",
            "液体/特殊相态（如 l 相）不按纯固相启用；闭合单格仅选择 s 类纯固相。",
            "未登记独立气相/流体 EOS 编译能力，闭合单格仅支持 gas=-。",
            "尚未登记通用 CT 空间投影/网格编译能力。",
        ],
        license=("Local GEMS-Selektor database snapshot; no separate SUPCRT data "
                 "license record is bound in this workspace."),
        license_status="unbound_no_local_license_evidence",
    ),
    "gems:psinagra2020": dict(
        profile="psinagra2020",
        source_id="gems:psinagra2020",
        title="PSI/Nagra 2020 main (NTB 21-03 local snapshot)",
        version_label="PSI/Nagra 2020 main ver2-1",
        branch="main",
        branches=("main",),
        filter="psinagra2020.main",
        files=(
            "compos.psinagra2020.main.pco.ver1-5",
            "dcomp.psinagra2020.main.ver2-1",
            "icomp.psinagra2020.main.ver2-1",
            "phase.psinagra2020.main.ver2-1",
            "reacdc.psinagra2020.main.ver2-1",
            "sdref.psinagra2020.main.ver2-1",
        ),
        gaps=[
            "仅装入 main 核心六件套；B/Cr/Co 补充库、沸石/EDTA/有机物补充记录未纳入。",
            "数据库自带静态 SIT 水相 aq_sit_p 未生成为活动模型；本闭合链仅生成 D/H/1 活度模型水相。",
            "main 快照未登记气/流体 EOS 编译能力，闭合单格仅支持 gas=-。",
            "PSI/Nagra 数据许可须另行核对并绑定；本地只读快照不构成许可结论。",
            "尚未登记通用 CT 空间投影/网格编译能力。",
        ],
        license=("PSI/Nagra 2020 (NTB 21-03 main snapshot) local GEMS-Selektor files; "
                 "no bound license acceptance in this workspace."),
        license_status="unbound_no_local_license_evidence",
    ),
}

# The observed record tag differs from the MINES schema for these two classes.
_TAG_OFFSET = {"icomp": 1, "dcomp": 1}


def _read_files(directory, profile):
    """Safely read exactly the profile's .ndx/.pdb pairs without modifying them."""
    require(isinstance(directory, (str, os.PathLike)) and str(directory).strip(),
            "请选择 GEMBASE 数据目录")
    path = Path(directory)
    require(".." not in path.parts, "GEMBASE 目录不能含上级路径")
    absolute = path.absolute()
    expected = set()
    for stem in profile["files"]:
        expected.add(stem + ".ndx")
        expected.add(stem + ".pdb")
    scope = f"{profile['title']} · {absolute}"
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(absolute.anchor, flags)
    try:
        for part in absolute.parts[1:]:
            child = os.open(part, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        missing = sorted(name for name in expected if name not in set(os.listdir(parent)))
        if missing:
            raise ValueError(scope + "\n缺少登记文件：\n" + "\n".join(missing))
        result = {}
        for name in sorted(expected):
            unsafe = f"{scope}\n拒绝链接或特殊文件 {name}，请使用原始常规文件"
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, unsafe)
            fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(fd)
                require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, unsafe)
                require(info.st_size <= MAX_BYTES,
                        f"{scope}\n文件超出 GEMBASE 支持范围 {name}")
                data = stream.read(info.st_size + 1)
                require(len(data) == info.st_size and
                        os.fstat(fd).st_mtime_ns == info.st_mtime_ns,
                        f"{scope}\n读取时文件已改变 {name}")
                result[name] = data
        return result
    finally:
        os.close(parent)


def scan_relaxed(name, index, data):
    """GEMBASE1 index/record scan accepting the observed SUPCRT tag offset."""
    kind = name.split(".")[0]
    rt, count, sizes = SCHEMA[kind]
    head = HEADER.unpack_from(index)
    require(head[0] == b"GEMBASE1" and index[:HEADER.size] == data[:HEADER.size],
            "header mismatch")
    nrec, stack, start = head[5:8]
    nfree = head[-1]
    require(stack == HEADER.size and start == stack + 200 * 8 and len(data) >= start,
            "layout")
    require(0 <= nfree <= 200, "deleted block count")
    ranges, rows, keys = [], [], set()
    for i in range(nfree):
        pos, size = struct.unpack_from("<ii", data, stack + 8 * i)
        require(start <= pos and size > 0 and pos + size <= len(data)
                and data[pos:pos + 2] == b"##", "deleted block")
        ranges.append((pos, pos + size))
    width = sum(sizes)
    require(nrec > 0 and len(index) == HEADER.size + nrec * (width + ENTRY.size),
            "index length")
    require(nrec <= (len(data) - start) // (RECORD.size + count * OBJECT.size),
            "record count")
    previous_raw, first_file = b"", index[HEADER.size + width + ENTRY.size - 1]
    allowed_tags = {rt}
    if kind in _TAG_OFFSET:
        allowed_tags.add(rt + _TAG_OFFSET[kind])
    for i in range(nrec):
        off = HEADER.size + i * (width + ENTRY.size)
        raw = index[off:off + width]
        require(previous_raw < raw and all(32 <= c < 127 for c in raw),
                "index ordering or key encoding")
        previous_raw = raw
        key = fields(raw, sizes)
        require(key not in keys, f"duplicate key {key}")
        keys.add(key)
        pos, size, file_no = ENTRY.unpack_from(index, off + width)
        require(file_no == first_file, "inconsistent index file number")
        end = pos + RECORD.size + size
        require(start <= pos and size > 0 and end <= len(data), f"bounds {key}")
        left, tag, nobj, length, _, right = RECORD.unpack_from(data, pos)
        require(left == right == b"$$" and tag in allowed_tags
                and (nobj, length) == (count, size), f"record {key}")
        packed, delim, content = data[pos + RECORD.size:end].partition(b"#")
        require(delim and packed == (":".join(key) + ":").encode("ascii"),
                f"packed key {key}")
        cursor, objects = 0, []
        for j in range(nobj):
            marker, typ, width_obj, n, m = OBJECT.unpack_from(content, cursor)
            cursor += OBJECT.size
            require(marker == b"^^" and min(n, m) >= 0, f"object header {key} {j}")
            length_obj = m if typ == 0 else width_obj * n * m
            if length_obj:
                require(content[cursor:cursor + 2] == b"~~",
                        f"object data {key} {j}")
                cursor += 2
            objects.append(content[cursor:cursor + length_obj])
            cursor += length_obj
        require(cursor == len(content), f"object length {key}")
        rows.append((key, pos, objects))
    ranges.sort()
    require(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "record overlap")
    return {"index_sha256": digest(index), "pdb_sha256": digest(data),
            "header_date": head[2].rstrip(b"\0").decode("ascii"),
            "active": nrec, "deleted_blocks_excluded": nfree, "record_type": tag,
            "objects_per_record": count, "key_fields_bytes": sizes,
            "keys_and_pdb_offsets": [[":".join(k), pos] for k, pos, _ in rows]}, rows


def _generic_inventory(meta, groups, components):
    formulas = {"dcomp": {}, "reacdc": {}}
    for kind in formulas:
        for _, key, _, obj in groups[kind]:
            try:
                formula = obj[2].split(b"\0")[0].strip().decode("ascii")
            except (UnicodeDecodeError, AttributeError):
                formula = ""
            # Preserve multiple keys even when a formula is absent; selection
            # validation checks formulas rather than silently substituting.
            formulas[kind][":".join(key)] = formula

    links = {"phase": Counter(), "reacdc": Counter()}

    def references(kind, raw, codes):
        require(len(raw) == 32 * len(codes) > 0, f"reference width {kind}")
        out = []
        for i, code in enumerate(codes.decode("ascii")):
            key = fields(raw[i * 32:i * 32 + 32], SCHEMA["dcomp"][2])
            item = {"stored": ":".join(key), "code": code}
            if code == "n" and kind == "reacdc":
                state = "new_species"
            else:
                source = {"d": "dcomp", "r": "reacdc"}.get(code)
                hits = components.get((source, key[:3]), []) if source else []
                if len(hits) == 1 and hits[0] == key:
                    state = "exact"
                elif len(hits) == 1:
                    state = ("unique_28_version_prefix"
                             if hits[0][-1].startswith(key[-1])
                             else "unique_28_version_differs")
                else:
                    state = "ambiguous" if hits else "missing"
                if state != "exact":
                    item["candidates_only"] = [":".join(k) for k in hits]
            item["match"] = state
            links[kind][state] += 1
            out.append(item)
        return out

    phases, reactions = [], []
    for name, key, offset, obj in groups["phase"]:
        refs = references("phase", obj[15], obj[17])
        require(len(refs) == struct.unpack_from("<h", obj[3])[0], "phase nDC")
        phases.append({"file": name, "key": ":".join(key), "pdb_offset": offset,
                       "model_code": obj[0][:6].decode("ascii"),
                       "stage": key[3] if len(key) > 3 else "",
                       "references": refs})
    for name, key, offset, obj in groups["reacdc"]:
        refs = references("reacdc", obj[3], obj[4])
        require(len(refs) == struct.unpack_from("<h", obj[5])[0], "reaction nDC")
        reactions.append({"file": name, "key": ":".join(key), "pdb_offset": offset,
                          "references": refs})
    return phases, reactions, links, formulas


def inspect_source(directory, source_id, branch=None):
    """Return a read-only catalogue of one exact registered GEMBASE profile."""
    require(source_id in PROFILES, f"未登记的 GEMBASE 来源 {source_id!r}")
    profile = PROFILES[source_id]
    if branch is None:
        branch = profile["branch"]
    require(branch in profile["branches"],
            f"请选择 {profile['title']} 的登记分支 " + "/".join(profile["branches"]))
    try:
        raw = _read_files(directory, profile)
    except (OSError, TypeError) as exc:
        raise ValueError(f"{profile['title']}\n目录或文件不可安全读取，拒绝符号链接。{exc}") from exc
    meta, groups, components = {}, defaultdict(list), defaultdict(list)
    tags = {}
    for name in sorted(n for n in raw if n.endswith(".ndx")):
        stem = name[:-4]
        try:
            meta[name], rows = scan_relaxed(name, raw[name], raw[stem + ".pdb"])
        except (KeyError, ValueError, struct.error) as exc:
            raise ValueError(f"{profile['title']}\n索引或记录损坏 {name}: {exc}") from exc
        kind = name.split(".")[0]
        tags[kind] = meta[name]["record_type"]
        for key, pos, obj in rows:
            groups[kind].append((name, key, pos, obj))
            if kind in ("dcomp", "reacdc"):
                components[(kind, key[:3])].append(key)
    try:
        require(set(SCHEMA) - set(groups) <= {"reacdc"}, "missing record class")
        groups.setdefault("reacdc", [])
        phases, reactions, links, formulas = _generic_inventory(meta, groups, components)
        compos_totals, compos_errors = _compos_inventory(groups)
    except (KeyError, ValueError, struct.error, UnicodeDecodeError) as exc:
        raise ValueError(f"{profile['title']}\n记录字段或引用异常: {exc}") from exc
    def keys(kind):
        return [k for n, row in meta.items()
                if n.startswith(kind + ".")
                for k, _ in row["keys_and_pdb_offsets"]]
    ic_keys = [tuple(k.split(":")) for k in keys("icomp")]
    ic_symbols = [k[0] for k in ic_keys]
    dcomp_keys = keys("dcomp")
    phase_keys = keys("phase")
    reacdc_keys = keys("reacdc")
    gas_keys = [k for k in dcomp_keys if k.startswith(("f:", "g:"))]
    fluid_phase_keys = [k for k in phase_keys if k.startswith(("f:", "g:"))]
    checks = {}
    conflicts = []
    conflict_details = []
    for label, records in [("Phase", phases), ("ReacDC", reactions)]:
        counts = Counter(ref["match"] for record in records for ref in record["references"])
        checks[label] = dict(counts)
        for record in records:
            for ref in record["references"]:
                if ref["match"] != "exact":
                    conflict_details.append(dict(
                        kind=label, record_key=record["key"],
                        file=record.get("file"), stored=ref.get("stored"),
                        code=ref.get("code"), match=ref["match"],
                        candidates=deepcopy(ref.get("candidates_only") or [])))
        for state, desc in [("unique_28_version_prefix", "版本仅前缀匹配"),
                            ("unique_28_version_differs", "版本不同"),
                            ("ambiguous", "候选不唯一"), ("missing", "找不到对应键")]:
            if counts[state]:
                conflicts.append(f"{label} 引用有 {counts[state]} 条{desc}，须原生核实")
    source = [(n, f["index_sha256"], f["pdb_sha256"]) for n, f in sorted(meta.items())]
    fingerprint = digest(json.dumps([profile["profile"], branch, source],
                                    separators=(",", ":")).encode())
    return {
        "source_kind": "gemsdb", "source_id": source_id,
        "profile": profile["profile"], "branch": branch,
        "fingerprint": fingerprint, "status": "closed_cell_profile",
        "executable": True, "version_label": profile["version_label"],
        "ic_symbols": ic_symbols, "ic_keys": [":".join(k) for k in ic_keys],
        "dcomp_keys": dcomp_keys, "reacdc_keys": reacdc_keys,
        "phase_keys": phase_keys, "gas_keys": gas_keys,
        "fluid_phase_keys": fluid_phase_keys, "files": meta,
        "phases": phases, "reactions": reactions,
        "formulas": formulas,
        "reference_checks": checks, "conflicts": conflicts,
        "conflict_details": conflict_details,
        "compos_totals": compos_totals, "compos_errors": compos_errors,
        "record_tags": tags,
        "warnings": list(profile["gaps"]),
        "profile_info": {
            "id": source_id, "title": profile["title"],
            "license": profile["license"], "license_status": profile["license_status"],
            "filter": profile["filter"], "gaps": list(profile["gaps"]),
        },
    }
