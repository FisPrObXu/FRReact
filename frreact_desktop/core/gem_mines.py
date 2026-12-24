"""Read-only MINES DB19.1 catalogue. This module cannot build a solver input."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import struct

# GEMSGUI GUI/Services4/visor.cpp, GUI/Dataman/{v_dbfile.h,v_dbm.h,v_object.cpp}.
# Restrict to the six observed classes and the object counts of this data version.
SCHEMA = {
    "sdref": (0, 9, (20, 5, 7)), "icomp": (3, 6, (6, 4, 22)),
    "dcomp": (4, 20, (4, 8, 16, 4)), "compos": (5, 20, (16, 4, 28)),
    "reacdc": (6, 20, (4, 8, 16, 4)), "phase": (8, 60, (4, 8, 16, 4, 16)),
}
HEADER = struct.Struct("<8s8s11s5siiiiBiii")
ENTRY = struct.Struct("<iiB")
RECORD = struct.Struct("<2sBBii2s")
OBJECT = struct.Struct("<2sbBii")
TARGETS = """Alunite Natroalunite Natralunite Alunite-Na Mg-Beidellite Muscovite Illite
Biotite Annite Phlogopite Chlorite Clinochlore Daphnite Chlorite-Mg Amesite-Mg
Fluorapatite Hydroxyapatite Apatite Magnetite Ilmenite Rutile Pyrite
Albite Anorthite Microcline Orthoclase Sanidine Enstatite Ferrosilite
Diopside Hedenbergite Quartz Diaspore Pyrophyllite Anhydrite Halite""".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def fields(data, sizes):
    require(len(data) == sum(sizes), "key width")
    parts = []
    offset = 0
    for size in sizes:
        parts.append(data[offset:offset+size].rstrip(b" ").decode("ascii"))
        offset += size
    return tuple(parts)


def scan_pair(name, index, data):
    kind = name.split(".")[0]
    rt, count, sizes = SCHEMA[kind]
    head = HEADER.unpack_from(index)
    require(head[0] == b"GEMBASE1" and index[:HEADER.size] == data[:HEADER.size], "header mismatch")
    nrec, stack, start = head[5:8]
    nfree = head[-1]
    require(stack == HEADER.size and start == stack + 200*8 and len(data) >= start, "layout")
    require(0 <= nfree <= 200, "deleted block count")
    ranges, rows, keys = [], [], set()
    for i in range(nfree):
        pos, size = struct.unpack_from("<ii", data, stack + 8*i)
        require(start <= pos and size > 0 and pos+size <= len(data) and data[pos:pos+2] == b"##",
                "deleted block")
        ranges.append((pos, pos+size))
    width = sum(sizes)
    require(nrec > 0 and len(index) == HEADER.size + nrec*(width+ENTRY.size), "index length")
    require(nrec <= (len(data)-start) // (RECORD.size+count*OBJECT.size), "record count")
    previous_raw, first_file = b"", index[HEADER.size+width+ENTRY.size-1]
    for i in range(nrec):
        off = HEADER.size + i*(width+ENTRY.size)
        raw = index[off:off+width]
        require(previous_raw < raw and all(32 <= c < 127 for c in raw), "index ordering or key encoding")
        previous_raw = raw
        key = fields(raw, sizes)
        require(key not in keys, f"duplicate key {key}")
        keys.add(key)
        pos, size, file_no = ENTRY.unpack_from(index, off+width)
        require(file_no == first_file, "inconsistent index file number")
        end = pos + RECORD.size + size
        require(start <= pos and size > 0 and end <= len(data), f"bounds {key}")
        ranges.append((pos, end))
        left, tag, nobj, length, _, right = RECORD.unpack_from(data, pos)
        require(left == right == b"$$" and (tag, nobj, length) == (rt, count, size), f"record {key}")
        packed, delim, content = data[pos+RECORD.size:end].partition(b"#")
        require(delim and packed == (":".join(key)+":").encode("ascii"), f"packed key {key}")
        cursor, objects = 0, []
        for j in range(nobj):
            marker, typ, width_obj, n, m = OBJECT.unpack_from(content, cursor)
            cursor += OBJECT.size
            require(marker == b"^^" and min(n, m) >= 0, f"object header {key} {j}")
            length = m if typ == 0 else width_obj*n*m
            if length:
                require(content[cursor:cursor+2] == b"~~", f"object data {key} {j}")
                cursor += 2
            objects.append(content[cursor:cursor+length])
            cursor += length
        require(cursor == len(content), f"object length {key}")
        rows.append((key, pos, objects))
    ranges.sort()
    require(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "record overlap")
    return {"index_sha256": digest(index), "pdb_sha256": digest(data),
            "header_date": head[2].rstrip(b"\0").decode("ascii"),
            "active": nrec, "deleted_blocks_excluded": nfree, "record_type": rt,
            "objects_per_record": count, "key_fields_bytes": sizes,
            "keys_and_pdb_offsets": [[":".join(k), pos] for k, pos, _ in rows]}, rows


# Support the observed DB19.1 distribution only. A branch needs every common
# pair and every phase pair in that branch. A release audit needs both branches.
_GROUPS = (
    "compos", "icomp", "reacdc", "sdref", "dcomp.aqueous", "dcomp.solids", "dcomp.gas",
    "phase.phases.withoutss", "phase.phases.withss.pure",
    *("phase.phases.withss.ss." + s for s in
      "actinolite apatite biotite celadonite chlorite cpx epidote feldspar garnet monazite "
      "olivine smectite talc xenotime zeolite".split()),
)
_STEMS = tuple(sorted((g + ".").replace(".", ".3rdparty.mines.", 1) + "ver2019" for g in _GROUPS))
_ALL_FILES = frozenset(stem + ext for stem in _STEMS for ext in (".ndx", ".pdb"))
_MAX_BYTES = 16 * 1024 * 1024


def _read_files(directory, *, branch=None):
    require(branch in (None, "withoutss", "withss"), "MINES 相分支须为 withoutss 或 withss")
    require(isinstance(directory, (str, os.PathLike)) and str(directory).strip(), "请选择 MINES 数据目录")
    path = Path(directory)
    require(".." not in path.parts, "MINES 目录不能含上级路径")
    absolute = path.absolute()
    scope = f"MINES DB19.1 · {branch or '全库'} · {absolute}"
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(absolute.anchor, flags)
    try:
        for part in absolute.parts[1:]:
            child = os.open(part, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        expected = {name for name in _ALL_FILES if branch is None
                    or not name.startswith("phase.") or f".phases.{branch}." in name}
        # GEM-Selektor's DB.default may contain multiple independent libraries.
        # Only enumerate their names. Never stat, open, hash or stage another library.
        names = {s for s in os.listdir(parent)
                 if ".3rdparty.mines." in s.lower() and s.lower().endswith((".ndx", ".pdb"))}
        missing, extra = sorted(expected - names), sorted(names - _ALL_FILES)
        if missing or extra:
            details = [scope]
            if missing:
                details.append(f"缺失 {len(missing)} 个文件，请核对所选分支的 .ndx/.pdb 文件对")
                details.extend(missing)
            if extra:
                details.append(f"未识别的 MINES 文件共 {len(extra)} 个，请核对版本及是否有重复副本")
                details.extend(extra[:10])
                if len(extra) > 10:
                    details.append(f"另有 {len(extra) - 10} 个未显示")
            raise ValueError("\n".join(details))
        result = {}
        for name in sorted(expected):
            unsafe = f"{scope}\n拒绝链接或特殊文件 {name}，请使用原始常规文件"
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, unsafe)
            fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(fd)
                require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, unsafe)
                require(info.st_size <= _MAX_BYTES, f"{scope}\n文件超出 DB19.1 支持范围 {name}，请核对版本")
                data = stream.read(info.st_size+1)
                require(len(data) == info.st_size and os.fstat(fd).st_mtime_ns == info.st_mtime_ns,
                        f"{scope}\n读取时文件已改变 {name}，请等待更新结束后重新核验")
                result[name] = data
        return result
    finally:
        os.close(parent)


def read_mines_inventory(directory, *, include_sulfur=False, branch=None):
    """Validate one MINES branch, or both branches by default for a release audit."""
    scope = f"MINES DB19.1 · {branch or '全库'} · {directory}"
    try:
        files = _read_files(directory, branch=branch)
    except (OSError, TypeError) as exc:
        raise ValueError(f"{scope}\n目录或文件不可安全读取，拒绝符号链接。请核对原始目录。{exc}") from exc
    meta, groups, components = {}, defaultdict(list), defaultdict(list)
    for name in sorted(n for n in files if n.endswith(".ndx")):
        stem = name[:-4]
        try:
            meta[name], rows = scan_pair(name, files[name], files[stem + ".pdb"])
        except (KeyError, ValueError, struct.error) as exc:
            raise ValueError(f"{scope}\nMINES 索引或记录损坏 {name}，{exc}。"
                             "请核对同版本的 .ndx 和 .pdb 文件对。") from exc
        kind = name.split(".")[0]
        for key, pos, obj in rows:
            groups[kind].append((name, key, pos, obj))
            if kind in ("dcomp", "reacdc"):
                components[(kind, key[:3])].append(key)
    try:
        info = _inventory(meta, groups, components, include_sulfur)
        if branch is None:
            # Keep the full-release audit byte-compatible with archived evidence.
            del info["formulas"]
        else:
            info["compos_totals"], info["compos_errors"] = _compos_inventory(groups)
        return info
    except (KeyError, ValueError, struct.error) as exc:
        raise ValueError(f"{scope}\nMINES 记录字段或引用异常，{exc}。请核对同版本的来源记录。") from exc


def _compos_inventory(groups):
    """Read the stored C vector per Compos record, without inferring it from names."""
    # GEMSGUI Modules/m_compos.cpp TCompos::ods_link, DB19.1 stored-object order.
    # SB contains the two leading IC key fields. Reject ambiguous prefixes and
    # unrepresentable records locally, so an unrelated recipe stays usable.
    prefixes = Counter(key[:2] for _, key, _, _ in groups["icomp"])
    widths = SCHEMA["icomp"][2][:2]
    stride = sum(widths)
    totals, errors = {}, {}
    for filename, key, _, obj in groups["compos"]:
        name = ":".join(key)
        try:
            n = struct.unpack_from("<h", obj[3])[0]
            require(n > 0 and len(obj[5]) == n * 8 and len(obj[7]) == n * stride,
                    "独立组分数与记录长度不符")
            record = {}
            for i, amount in enumerate(struct.unpack(f"<{n}d", obj[5])):
                prefix = fields(obj[7][i*stride:(i+1)*stride], widths)
                symbol = prefix[0]
                require(symbol and prefixes[prefix] == 1 and symbol not in record,
                        f"独立组分 {prefix} 缺失或不唯一")
                require(math.isfinite(amount), f"{symbol} 用量非有限数")
                record[symbol] = amount
            totals[name] = record
        except (ValueError, struct.error) as exc:
            totals[name] = None
            errors[name] = f"{filename} · {name} · {exc}"
    return totals, errors


def _inventory(meta, groups, components, include_sulfur):
    require(set(groups) == set(SCHEMA), "missing record class")
    ics = [k[0] for _, k, _, _ in groups["icomp"]]
    coverage = {target: {"species": [], "phase_or_member": []} for target in TARGETS}
    aqueous = {elem: [] for elem in ["P", "Ti", "B", "Br", "Li", "Mn", "N"]}
    if include_sulfur:
        aqueous["S"] = []
    formulas = {"dcomp": {}, "reacdc": {}}
    for kind in formulas:
        for _, key, _, obj in groups[kind]:
            formula = obj[2].split(b"\0")[0].strip().decode("ascii")
            item = {"source": kind, "key": ":".join(key), "formula": formula}
            require(item["key"] not in formulas[kind], f"duplicate {kind} key {key}")
            formulas[kind][item["key"]] = formula
            if key[2] in coverage:
                coverage[key[2]]["species"].append(item)
            if key[0] == "a":
                for token in set(re.findall("[A-Z][a-z]?", formula)).intersection(aqueous):
                    aqueous[token].append(item)

    # Retain the original key even where the first 28 bytes have a unique hit.
    links = {"phase": Counter(), "reacdc": Counter()}
    def references(kind, raw, codes):
        require(len(raw) == 32*len(codes) > 0, f"reference width {kind}")
        out = []
        for i, code in enumerate(codes.decode("ascii")):
            key = fields(raw[i*32:i*32+32], SCHEMA["dcomp"][2])
            item = {"stored": ":".join(key), "code": code}
            if code == "n" and kind == "reacdc":
                state = "new_species"
            else:
                source = {"d": "dcomp", "r": "reacdc"}[code]
                hits = components.get((source, key[:3]), [])
                if len(hits) == 1 and hits[0] == key:
                    state = "exact"
                elif len(hits) == 1:
                    state = "unique_28_version_prefix" if hits[0][-1].startswith(key[-1]) else "unique_28_version_differs"
                else:
                    state = "ambiguous" if hits else "missing"
                if state != "exact":
                    item["candidates_only"] = [":".join(k) for k in hits]
            item["match"] = state
            links[kind][state] += 1
            out.append(item)
        return out

    branch_counts, phases, reactions = defaultdict(Counter), [], []
    for name, key, offset, obj in groups["phase"]:
        branch = name.split(".phases.")[1].split(".ver")[0]
        family = "withss.ss" if branch.startswith("withss.ss.") else branch
        require(family in ("withss.ss", "withss.pure", "withoutss"), "unknown branch")
        branch_counts[family][key[0]] += 1
        refs = references("phase", obj[15], obj[17])
        require(len(refs) == struct.unpack_from("<h", obj[3])[0], "phase nDC")
        item = {"file": name, "branch": branch, "key": ":".join(key), "pdb_offset": offset,
                "model_code": obj[0][:6].decode("ascii"), "references": refs}
        phases.append(item)
        for label in {key[2]} | {r["stored"].split(":")[2] for r in refs}:
            if label in coverage:
                coverage[label]["phase_or_member"].append([branch, item["key"]])
    for _, key, offset, obj in groups["reacdc"]:
        refs = references("reacdc", obj[3], obj[4])
        require(len(refs) == struct.unpack_from("<h", obj[5])[0], "reaction nDC")
        item = {"key": ":".join(key), "pdb_offset": offset, "references": refs}
        if key[1] == "Ti":
            item.update(TCint_raw=struct.unpack("<ff", obj[10]), P_int_raw=struct.unpack("<ff", obj[11]),
                        source_key=obj[18].split(b"\0")[0].decode("ascii"))
        reactions.append(item)
    return {"format": "MINES DB19.1.default GEMBASE1 ver2019",
            "scope": "Local index and binary structure only. No thermodynamic export, solving, or remapping.",
            "pairs": len(meta), "active_by_class": {k: len(v) for k, v in groups.items()},
            "phase_counts_by_branch_and_state": branch_counts, "IC_symbols": ics,
            "reference_checks": links, "target_names_exact": coverage,
            "aqueous_formula_tokens": aqueous, "formulas": formulas,
            "files": meta, "phase_references": phases, "reaction_references": reactions}


def inspect_mines(directory, branch="withoutss"):
    """Return a JSON-compatible catalogue for exactly one phase branch. Raises ValueError."""
    require(branch in ("withoutss", "withss"), "请选择一个 MINES 相分支 withoutss 或 withss")
    data = read_mines_inventory(directory, include_sulfur=True, branch=branch)
    files = data["files"]
    def keys(kind):
        return [k for n, row in files.items() if n.startswith(kind + ".")
                for k, _ in row["keys_and_pdb_offsets"]]

    phases = data["phase_references"]
    dcs, phase_keys = keys("dcomp"), keys("phase")
    conflicts = []
    checks = {}
    for label, records in [("Phase", phases), ("ReacDC", data["reaction_references"])]:
        counts = Counter(ref["match"] for record in records for ref in record["references"])
        checks[label] = dict(counts)
        for state, desc in [("unique_28_version_prefix", "版本仅前缀匹配"),
                            ("unique_28_version_differs", "版本不同"),
                            ("ambiguous", "候选不唯一"), ("missing", "找不到对应键")]:
            if counts[state]:
                conflicts.append(f"{label} 引用有 {counts[state]} 条{desc}，须原生核实")
    source = [(n, f["index_sha256"], f["pdb_sha256"]) for n, f in sorted(files.items())]
    return {
        "status": "catalog_only", "executable": False, "branch": branch,
        "fingerprint": digest(json.dumps([branch, source], separators=(",", ":")).encode()),
        "aqueous_formula_tokens": data["aqueous_formula_tokens"], "formulas": data["formulas"],
        "compos_totals": data["compos_totals"], "compos_errors": data["compos_errors"],
        "ic_symbols": data["IC_symbols"], "ic_keys": keys("icomp"),
        "dcomp_keys": dcs, "reacdc_keys": keys("reacdc"), "phase_keys": phase_keys,
        "gas_keys": [k for k in dcs if k.startswith(("f:", "g:"))],
        "fluid_phase_keys": [k for k in phase_keys if k.startswith(("f:", "g:"))],
        "files": files, "phases": phases, "reactions": data["reaction_references"],
        "reference_checks": checks, "conflicts": conflicts,
        "warnings": ["仅可读目录，未生成或回读 GEMS3K 原生体系，不能计算。",
                     "气体组分与自由流体相均属候选，受限液相方案须排除自由流体相并核对导出清单。",
                     "相与反应引用须核实原生解析结果，禁止自动替换版本。"],
    }
