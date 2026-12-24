"""Content-addressed GEMS3K JSON systems. Pure I/O, independent of native runtimes."""
import hashlib
import json
import math
from pathlib import Path
import shlex

PHREEQC = "PhreeqcRM"
GEMS = "GEMS3K"
FORMAT = "frreact.gems3k-table/1"
ROLES = ("dch", "ipm", "dbr")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def fingerprint(data):
    return digest(canonical(data))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def engine(spec, *, legacy=False):
    """Legacy forms must identify chemistry independently of the transport backend."""
    require(isinstance(spec, dict), "化学配置须为对象")
    if "chemistry_engine" not in spec:
        model = spec.get("schema") in (None, "frreact.model-spec/1") and "database_id" in spec
        require(legacy or model, "缺少化学引擎或可识别的原生旧版绑定，输运后端不能指定化学引擎")
    key = spec.get("chemistry_engine", PHREEQC)
    require(key in (GEMS, PHREEQC), f"不支持的化学引擎 {key!r}")
    require(key == GEMS or not {"gem_system","gem_phase_map","resolved_phases"}.intersection(spec),
            "体系与引擎标识冲突")
    return key


def _unique(items):
    out = {}
    for k, v in items:
        require(k not in out, f"JSON 重复字段 {k}")
        out[k] = v
    return out


def parse(blob, role):
    raw = json.loads(blob, object_pairs_hook=_unique)
    require(isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict),
            f"{role} 应只含一份记录")
    doc = raw[0]
    require(isinstance(doc.get("set"), str) and doc["set"].strip()
            and isinstance(doc.get(role), dict), f"缺少 set 或 {role}")
    json.dumps(doc, allow_nan=False)
    return doc["set"], doc[role]


def _vector(data, name, n, *, labels=False):
    # Empty solution axes may be omitted for pure-phase systems.
    if n == 0 and name not in data:
        return []
    values = data.get(name)
    require(isinstance(values, list) and len(values) == n, f"{name} 长度应为 {n}")
    for v in values:
        if labels:
            require(isinstance(v, str) and v.strip() and "\x00" not in v, f"{name} 名称无效")
        else:
            require(type(v) in (float, int) and math.isfinite(v), f"{name} 数值无效")
    return values


def check_tp(system, temperature_C, pressure_Pa):
    errors = []
    for name, value, axis in (("温度 °C", temperature_C, system["temperature_C"]),
                              ("绝对压力 Pa", pressure_Pa, system["pressure_Pa"])):
        if type(value) not in (float, int) or not math.isfinite(value):
            errors.append(f"{name} 缺失或无效")
        elif not axis[0] <= value <= axis[-1]:
            errors.append(f"{name} {value:g} 超出 [{axis[0]:g}, {axis[-1]:g}]")
    require(not errors, "，".join(errors))


def check_node(system, node):
    """Validate the complete bridge axes. DBR total amounts include every phase."""
    ni, nd, np = (len(system[k]) for k in ("components", "species", "phases"))
    ns = system["solutions"]
    require(isinstance(node, dict) and type(node.get("TK")) in (float, int), "缺少节点绝对温度")
    check_tp(system, round(node["TK"] - 273.15, 10), node.get("P"))
    for n, fields in ((ni, ("bIC", "rMB", "uIC", "bSP")), (nd, ("xDC", "gam", "dll", "dul")),
                      (np, ("xPH", "omPH")), (ns, ("vPS", "mPS", "xPA", "amru", "amrl")),
                      (ni*ns, ("bPS",))):
        for k in fields:
            _vector(node, k, n)
    if "aPH" in node or system.get("surface_area"):
        _vector(node, "aPH", np)
    for key in ("NodeHandle", "NodeTypeHY", "NodeTypeMT", "NodeStatusFMT", "NodeStatusCH", "IterDone"):
        require(type(node.get(key)) is int, f"{key} 须为整数")
    for key in ("Vs", "Vi", "Ms", "Mi", "Hs", "Hi", "Gs", "IS", "pH", "pe", "Eh", "Tm", "dt"):
        if not ns and key in ("IS", "pH", "pe", "Eh") and key not in node:
            continue
        require(type(node.get(key)) in (int, float) and math.isfinite(node[key]), f"{key} 缺失或无效")
    require(all(0 <= lo <= hi for lo, hi in zip(node["dll"], node["dul"])),
            "物种下限或上限不合法")


def inspect_system(entry):
    """Accept the full-axis -j DCH/IPM/DBR format, never follow an external path."""
    path = Path(entry).expanduser()
    require(path.is_file() and not path.is_symlink(), "缺少独立的 GEMS3K 清单文件")
    path = path.resolve()
    listing = path.read_bytes()
    parts = shlex.split(listing.decode("utf-8-sig"), comments=False)
    require(len(parts) == 4 and parts[0] == "-j", "仅支持 -j DCH IPM DBR 三文件温压表")
    require(len(set(parts[1:])) == 3, "清单文件重名")
    payload, sets, fields, hashes = {}, [], {}, {}
    for role, filename in zip(ROLES, parts[1:]):
        p = path.parent / filename
        require(Path(filename).name == filename and "\\" not in filename and
                not p.is_symlink() and p.is_file(), f"{role} 文件须在清单同一目录且不是链接")
        payload[role] = p.read_bytes()
        hashes[role] = digest(payload[role])
        name, fields[role] = parse(payload[role], role)
        sets.append(name)
    require(len(set(sets)) == 1, "DCH、IPM、DBR 的 set 不一致")
    d, ipm, node = (fields[k] for k in ROLES)
    for k in ("nIC", "nDC", "nPH", "nTp", "nPp"):
        require(type(d.get(k)) is int and d[k] > 0, f"无效的 {k}")
    require(type(d.get("nPS")) is int and d["nPS"] >= 0, "无效的 nPS")
    ni, nd, np, ns = (d[k] for k in ("nIC", "nDC", "nPH", "nPS"))
    require(ns <= np <= nd and d.get("mLook") == 0, "需矩形预制温压表及完整相轴")
    for key, axis in (("nIC", "xic"), ("nDC", "xdc"), ("nPH", "xph")):
        require(d.get(key+"b") == d[key] and d.get(axis) == list(range(d[key])),
                f"暂不支持裁剪或重排的 {axis}")
    require(d.get("nPSb") == ns, "缺少完整溶液相轴")
    ic, dc, ph = (_vector(d, k, n, labels=True) for k, n in
                  (("ICNL", ni), ("DCNL", nd), ("PHNL", np)))
    require(len(set(ic)) == ni and len(set(ph)) == np, "独立组分或相名重复")
    counts = _vector(d, "nDCinPH", np)
    require(all(type(i) is int and i > 0 for i in counts) and sum(counts) == nd,
            "相内物种数与总数不一致")
    require(d.get("nDCs") == sum(counts[:ns]) and all(n == 1 for n in counts[ns:]),
            "溶液与纯相的物种分区不一致")
    phase_index = [j for j, count in enumerate(counts) for _ in range(count)]
    require(len(set(zip(phase_index, dc))) == nd, "同一相中物种名重复")
    for k, n in (("ICmm", ni), ("DCmm", nd), ("A", ni*nd),
                 ("G0", nd*d["nTp"]*d["nPp"]), ("V0", nd*d["nTp"]*d["nPp"])):
        _vector(d, k, n)
    for k, n in (("ccIC", ni), ("ccDC", nd), ("ccPH", np)):
        _vector(d, k, n, labels=True)
    if not ns:
        # TMultiBase 5.4.1 allocates kMod etc. only for FIs>0 AND Ls>0.
        # Its JSON reader still attempts to write supplied arrays through null pointers.
        safe = {"B", "Pparc", "fDQF", "lnGmf", "RLC", "RSC", "DLL", "DUL",
                "Aalp", "Sigw", "Sigg", "YOF", "dcMod", "ID_key", "PV", "PSOL",
                "PAalp", "PSigm", "Lads", "FIa", "FIat", "pKin", "tMin"}
        require(all(k in safe or k.startswith("pa_") for k in ipm),
                "纯固相 IPM 含不适用字段")
        require(d["ccPH"] == ["s"]*np and d["ccDC"] == ["O"]*nd
                and ipm.get("pa_PE") == 0 and "z" not in d["ccIC"],
                "无溶液时仅支持不含电荷轴的纯固相")
    temperatures = _vector(d, "TKval", d["nTp"])
    pressures = _vector(d, "Pval", d["nPp"])
    for axis in (temperatures, pressures):
        require(axis[0] > 0 and all(x < y for x, y in zip(axis, axis[1:])), "温压轴须严格递增")
    models = _vector(ipm, "sMod", ns, labels=True)
    if d["ccPH"][0] == "a":
        for k in ("denW", "denWg", "epsW", "epsWg"):
            _vector(d, k, 5*d["nTp"]*d["nPp"])
    for k, n in (("B", ni), ("DLL", nd), ("DUL", nd), ("Pparc", nd),
                 ("LsMod", ns*3), ("LsMdc", ns*3), ("LsMdc2", ns*3)):
        _vector(ipm, k, n)
    # Check the full table, not just the DBR's default temperature and pressure.
    points = len(temperatures)*len(pressures)
    signatures = {}
    duplicates = []
    for i in range(ns):
        if d["ccPH"][i] != "s":
            continue
        signature = tuple(sorted((dc[j], tuple(d["A"][j*ni:(j+1)*ni]),
                                  tuple(d["G0"][j*points:(j+1)*points]))
                                 for j, owner in enumerate(phase_index) if owner == i))
        if signature in signatures:
            duplicates.append([signatures[signature], ph[i]])
        else:
            signatures[signature] = ph[i]
    require(all(type(ipm.get(k)) in (int, float) and ipm[k] > 0
                for k in ("pa_DHB", "pa_DK")), "IPM 求解设置缺失")
    summary = dict(schema=FORMAT, name=sets[0], files=hashes, listing_sha256=digest(listing),
                   components=ic, species=dc, phases=ph, solutions=ns, phase_index=phase_index,
                   models=models, duplicate_solutions=duplicates, surface_area=bool(d.get("fAalp")),
                   temperature_C=[round(t - 273.15, 10) for t in temperatures],
                   pressure_Pa=pressures, DHB=ipm["pa_DHB"], DK=ipm["pa_DK"])
    check_node(summary, node)
    return summary, payload


def register(entry, source, mode="AIA"):
    summary, _ = inspect_system(entry)
    require(isinstance(source, str) and source.strip(), "请填写体系来源与版本")
    require(mode in ("AIA", "SIA"), "初猜模式无效")
    return dict(entry=str(Path(entry).resolve()), system=summary, sha256=fingerprint(summary),
                source=source.strip(), mode=mode)


def verified(binding):
    """Read bytes once and give these exact bytes to TNode, with no second file lookup."""
    require(isinstance(binding, dict) and isinstance(binding.get("entry"), str),
            "尚未绑定 GEMS3K 体系")
    require(binding.get("mode") in ("AIA", "SIA") and isinstance(binding.get("source"), str)
            and binding["source"].strip(), "来源或初猜模式缺失")
    system, payload = inspect_system(binding["entry"])
    require(system == binding.get("system") and fingerprint(system) == binding.get("sha256"),
            "体系指纹已改变，请重新核验并另存修订")
    return system, payload
