"""Register spatial results derived from a run's immutable accepted SEM-3 state."""
from functools import lru_cache
from io import BytesIO
from itertools import chain
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from frreact_core.geochemistry.v250.runtime_checkpoint import RollingStore
from frreact_core.locations import asset_path

from .. import paths
from .object_model import FieldSet, VariableDescriptor, sha256_file, stable_id



@lru_cache(maxsize=128)
def _digest(path, signature):
    return sha256_file(path)


def digest(path):
    stat = path.stat()
    return _digest(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@lru_cache(maxsize=8)
def _grid(package, index_sha):
    model = json.loads((package / "model.json").read_bytes())
    grid = model["grid"]
    with np.load(package / "arrays.npz", allow_pickle=False) as arrays:
        bulk = arrays["source--bulk_m3"]
    if tuple(grid["shape_zyx"]) != bulk.shape or not np.all(np.isfinite(bulk) & (bulk > 0)):
        raise ValueError(f"无效的计算网格体积 {package}")
    return grid, bulk


def package_database(package, index):
    """Read the actual packaged database identity, including older unpinned packages."""
    files = index.get("files", {})
    if "database.dat" not in files:
        return "", ""
    database_sha = index["model"]["database_sha256"]
    if (database_sha != files["database.dat"] or digest(package/"database.dat") != database_sha
            or digest(package/"model.json") != files["model.json"]):
        raise ValueError(f"模型包中的数据库或模型文件指纹不符 {package}")
    return json.loads((package/"model.json").read_bytes())["database"], database_sha


def verified_package(plan):
    package = asset_path(plan["package"]).resolve()
    index_sha = plan["package_sha256"]
    if digest(package / "package.json") != index_sha:
        raise ValueError(f"分支计划的模型包指纹不符 {package}")
    index = json.loads((package / "package.json").read_bytes())
    database_id, database_sha = package_database(package,index)
    if not database_sha or digest(package/"arrays.npz") != index["files"]["arrays.npz"]:
        raise ValueError(f"空间场所用模型包的数据库或网格指纹不符 {package}")
    grid, bulk = _grid(package, index_sha)
    return dict(path=package, sha=index_sha, database_id=database_id, database_sha256=database_sha,
                grid=grid, bulk=bulk, model=index["model"])


def inherited_field_source(study, row):
    """Locate the verified initial field of a replay before its first own commit."""
    parent=row.get("migration_parent")
    if not parent or row.get("recovery_head") or row["accepted_clock_s"]!=parent["elapsed_s"]:
        return None
    case=Path(row["sample"])/row["branch"]
    frozen=study.parent/"frreact-all-phase-150y"
    expected=parent.get("receipt_sha256")
    identifier=parent["checkpoint"]
    source=None
    if parent["backend"]=="PETSc" and expected:
        retained = (study/"comparisons"/"sources").glob(f"*/{case.as_posix()}/source.json")
        for receipt in chain((study/"implementation").glob("*/source.json"), retained):
            if digest(receipt)!=expected:
                continue
            item=json.loads(receipt.read_bytes())
            if (item.get("parent")==identifier and item.get("sample")==row["sample"]
                    and item.get("branch")==row["branch"] and item["interval_s"][0]==row["accepted_clock_s"]):
                source=receipt.parent/"states"/identifier/"manifest.json",item["parent_manifest_sha256"]
            break
    elif parent["backend"]=="SciPy":
        branch=frozen/case
        if parent.get("stage"):
            milestones=branch/"milestones"
            marker=json.loads((milestones/f"stage-{parent['stage']}.json").read_bytes())
            if (marker["checkpoint"],marker["elapsed_s"],marker["checkpoint_sha256"])==(
                    identifier,parent["elapsed_s"],parent["checkpoint_sha256"]):
                source=milestones/"states"/identifier/"manifest.json",marker["checkpoint_sha256"]
        elif expected:
            ledger=branch/"steps.jsonl"
            if ledger.is_file() and digest(ledger)==expected:
                store=branch/"checkpoints"
                for ref in json.loads((store/"HEAD.json").read_bytes()):
                    if ref["id"]==identifier:
                        source=store/identifier/"manifest.json",ref["sha256"]
                        break
            else:
                for receipt in (frozen/"diagnostics"/"high-transport").glob("native-*.json"):
                    if digest(receipt)!=expected:
                        continue
                    item=json.loads(receipt.read_bytes())
                    transport=receipt.parent/item["transport_receipt"]
                    if (item["parent"]==identifier and item["sample"]==row["sample"]
                            and item["branch"]==row["branch"] and digest(transport)==item["transport_receipt_sha256"]):
                        location=json.loads(transport.read_bytes())["parent_manifest"]
                        source=study.parents[2]/location["path"],item["parent_manifest_sha256"]
                    break
    if source is None:
        return None
    manifest,fingerprint=source
    if manifest.parent.name!=identifier or digest(manifest)!=fingerprint:
        raise ValueError(f"迁移父态清单与已登记的指纹不符 {manifest}")
    return dict(id=identifier,sha256=fingerprint,store=str(manifest.parents[1]),backend=parent["backend"])


def _variables(model, *, extended=False, faces=False, mapping=None, pore_split=False):
    specs = {
        "end_water_pressure_Pa": ("pressure_Pa", "水相绝对压力", "Pa", "hydraulics"),
        # These historical keys sum class_pore_m3, including unoccupied throat volume.
        "pore_body_m3": ("pore_body_m3", "自由孔隙总体积（含空余孔喉）" if extended else "自由孔隙总体积", "m³", "pore"),
        "pore_body_fraction": ("pore_body_fraction", "自由孔隙率（含空余孔喉）" if extended else "自由孔隙率", "m³/m³", "pore"),
    }
    views = {key:dict(member=member, label=label, unit=unit, domain=domain)
             for key,(member,label,unit,domain) in specs.items()}
    for i, name in enumerate(model["phases"]):
        views[f"mineral_{name}_stock_mol"] = dict(member="mineral_stock_mol", component=i,
            label=f"{name} · 各材料总库存", unit="mol", domain="mineral")
    for i, name in enumerate(model["components"]):
        views[f"mobile_{name}_mol_L"] = dict(member="mobile_concentration_mol_L", component=i,
            label=f"{name} · 移动水组分浓度", unit="eq/L" if name=="Charge" else "mol/L", domain="aqueous")
        if extended:
            views[f"interface_{name}_mol_L"] = dict(member="interface_concentration_mol_L", component=i,
                label=f"{name} · 界面水浓度（无界面留空）",unit="eq/L" if name=="Charge" else "mol/L",domain="aqueous")
    if extended:
        raw = {v:k for k,v in mapping["source_to_model"].items()} if mapping else {}
        empty = set(mapping.get("empty_body_slots", ())) if mapping else set()
        if mapping and (len(raw) != len(mapping["source_to_model"]) or empty.intersection(raw)
                        or set(raw) | empty != set(model["classes"])
                        or any(mapping.get("model_counts", {}).get(k) != 0 for k in empty)):
            raise ValueError("CT 分区与材料轴不符，空位必须明确登记且体素数为零")
        for i,name in enumerate(model["classes"]):
            # Preserve native component indices after an unoccupied capacity slot.
            if name in empty:
                continue
            material = f"材料 {name}" + (f" · CT 标签 {raw[name]}" if raw else "")
            views[f"class_{name}_K_m2"]=dict(member="class_K_m2", component=i,
                label=f"{material} · 渗透率",unit="m²",domain="hydraulics")
        for key,title in (("film_volume_m3","界面水体积"),("throat_capacity_m3","孔喉容量")):
            views[key]=dict(member=key,label=title,unit="m³",domain="pore")
        if pore_split:
            for key,title in (("pore_chamber_m3","孔体自由体积（不含孔喉）"),
                              ("throat_free_m3","孔喉空余体积"),("throat_filled_m3","孔喉矿物占用体积")):
                views[key]=dict(member=key,label=title,unit="m³",domain="pore")
        if faces:
            for axis in "xyz":
                key=f"applied_q{axis}_m3_s"
                views[key]=dict(member=key,label=f"本步 +{axis} 内面净流量（外边界留空）",unit="m³/s",domain="hydraulics")
    return views


def _throat_fields(model, capacity, deposited, inventory, target_pore, pore, shape):
    from frreact_core.geochemistry.v250.ct_throats import capacity_digest, check_inventory
    spec = model["ct_throat"]
    if capacity_digest(capacity) != spec["capacity_sha256"]:
        raise ValueError("孔喉容量与接受模型指纹不一致")
    molar = np.asarray(spec["molar_volume_m3"], dtype=float)
    check_inventory(deposited, capacity, molar, inventory, target_pore)
    filled = deposited @ molar
    free = np.maximum(capacity - filled, 0.)
    return dict(pore_chamber_m3=(pore - free).reshape(shape),
                throat_filled_m3=filled.reshape(shape), throat_free_m3=free.reshape(shape))


def _write_fields(checkpoint, package, target, *, extended=False, pore_split=False):
    model, bulk = package["model"], package["bulk"]
    shape = tuple(checkpoint.manifest["shape_zyx"])
    if bulk.shape != shape:
        raise ValueError("接受态与模型包网格不一致")
    n = checkpoint.cells
    stock = np.empty((n, len(model["phases"])))
    pore = np.empty(n)
    pressure = np.empty(n)
    owners = np.empty(n, dtype=int)
    reservoirs = {}
    if extended:
        film=np.full((n,len(model["components"])),np.nan)
        volume=np.zeros(n)
        permeability=np.empty((n,len(model["classes"])))
        throat=np.empty(n)
    if pore_split:
        spec = model["ct_throat"]
        target_class = model["classes"].index(spec["class_id"])
        indices = [model["phases"].index(k) for k in spec["phases"]]
        deposited = np.empty((n,len(indices)))
        inventory = np.empty_like(deposited)
        target_pore = np.empty(n)
    for row in checkpoint.read_cells():
        i = row["cell"]
        pressure[i] = row["pressure_Pa"]
        pore[i] = sum(row["class_pore_m3"])
        if pore_split:
            amounts = row["throat_stock_mol"]
            if len(amounts) != len(indices):
                raise ValueError("接受态孔喉矿物轴不符")
            deposited[i] = amounts
            inventory[i] = [row["class_stock_mol"][target_class][j] for j in indices]
            target_pore[i] = row["class_pore_m3"][target_class]
        if extended:
            permeability[i]=row["class_K_m2"]
            throat[i]=row["throat_capacity_m3"]
            if "film" in row:
                volume[i],_,film[i]=row["film"]
                if volume[i]<=0 or not np.isfinite(film[i]).all():
                    raise ValueError("无效的界面水接受场")
        stock[i] = np.sum(row["class_stock_mol"], axis=0)
        owner = row.get("mobile_owner", i)
        owners[i] = owner
        if "mobile" in row:
            if owner in reservoirs:
                raise ValueError("接受态移动水储库重复")
            reservoirs[owner] = row["mobile"][2]
    concentration = np.asarray([reservoirs[owner] for owner in owners])
    if concentration.shape != (n, len(model["components"])):
        raise ValueError("接受态移动水组分数与模型不一致")
    arrays = dict(pressure_Pa=pressure.reshape(shape), pore_body_m3=pore.reshape(shape),
                  pore_body_fraction=pore.reshape(shape)/bulk,
                  mineral_stock_mol=stock.reshape(*shape, -1),
                  mobile_concentration_mol_L=concentration.reshape(*shape, -1))
    if extended:
        arrays.update(film_volume_m3=volume.reshape(shape),throat_capacity_m3=throat.reshape(shape),
                      class_K_m2=permeability.reshape(*shape,-1))
    if pore_split:
        arrays.update(_throat_fields(model,throat,deposited,inventory,target_pore,pore,shape))
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("接受场含有无效数值")
    if extended:
        arrays["interface_concentration_mol_L"]=film.reshape(*shape,-1)
        if "applied-faces.npz" in checkpoint.manifest["artifacts"]:
            with np.load(BytesIO(checkpoint.read_artifact("applied-faces.npz")),allow_pickle=False) as data:
                for dim,axis in enumerate("zyx"):
                    values=np.full(shape,np.nan)
                    slices=[slice(None)]*3
                    slices[dim]=slice(None,-1)
                    q=data["q"+axis]
                    if q.shape!=values[tuple(slices)].shape or not np.isfinite(q).all():
                        raise ValueError("内面流量与网格不符")
                    values[tuple(slices)]=q
                    arrays[f"applied_q{axis}_m3_s"]=values
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".npz", delete=False) as stream:
        temp = Path(stream.name)
    try:
        np.savez_compressed(temp, **arrays)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def register_accepted_fields(catalog, run, plan, package, head_dir, ref, elapsed, *, inherited=None, archive_source=None):
    if inherited and not ref:
        head_dir=Path(inherited["store"])
        ref={"id":inherited["id"],"sha256":inherited["sha256"]}
    if not ref:
        parent = plan["parent"]
        if elapsed != 0 or parent["clock_s"] != 0:
            return
        head_dir = package["path"].parent / "checkpoints"
        head = head_dir / "HEAD.json"
        ref = dict(id=parent["checkpoint"], sha256=parent["checkpoint_sha256"])
        if not head.is_file() or ref not in json.loads(head.read_bytes()):
            return
    field_id = stable_id("fld", run, package["sha"], ref["sha256"], "accepted-grid-v1")
    extended=bool(package["model"].get("ct_throat") and package["model"].get("classes"))
    # Keep all frozen comparison files and older Qt evidence at their original paths.
    pore_split = extended and "geohistory_input" in package["grid"]
    suffix="-dual-pores.npz" if pore_split else "-dual.npz" if extended else ".npz"
    target = paths.CACHE_DIR / "accepted-fields" / package["sha"] / (ref["sha256"] + suffix)
    checkpoint = RollingStore(head_dir)._open(ref) if archive_source else None
    grid = package["grid"]
    native = grid["native_coordinates"]
    direction = np.asarray(native["direction"])
    fine = np.asarray(native["spacing"])
    spacing = fine * grid["factor"]
    # Use the same operation order as the native stage exporter and its Qt reader.
    corner = np.asarray(native["origin"]) - direction @ (.5*fine)
    center = corner + direction @ (.5*spacing)
    mapping = grid.get("geohistory_input", {}).get("label_mapping")
    if mapping and mapping["model_sha256"] != package["model"]["ct_mask_sha256"]:
        raise ValueError("样品的 CT 映射与计算网格指纹不符")
    cached = catalog.get_field_set(field_id)
    if cached and Path(cached["path"])==target and target.is_file():
        meta = json.loads(cached["meta_json"])
        if (digest(target) == meta.get("sha256") and cached["time_s"] == elapsed
                and cached["run_id"] == run and meta.get("accepted_checkpoint") == ref["id"]
                and meta.get("manifest_sha256") == ref["sha256"] and meta.get("package_sha256") == package["sha"]
                and meta.get("database_sha256") == package["database_sha256"]
                and meta.get("axis_order") == "ZYX" and meta.get("label_mapping") == mapping
                and not meta.get("source_unavailable")):
            if json.loads(cached["origin_json"]) != center.tolist():
                catalog.execute("UPDATE field_sets SET origin_json=? WHERE id=?", (json.dumps(center.tolist()),field_id))
            if archive_source and meta.get("archive_source") != archive_source:
                meta.update(archive_source=archive_source, manifest_path=str(checkpoint.directory/"manifest.json"))
                catalog.execute("UPDATE field_sets SET meta_json=? WHERE id=?", (json.dumps(meta),field_id))
            return field_id
    checkpoint = checkpoint or RollingStore(head_dir)._open(ref)
    manifest = checkpoint.manifest
    model = manifest["metadata"]["model"]
    if manifest["clock_s"] != elapsed or any(model.get(k) != package["model"].get(k)
            for k in ("components", "phases", "classes", "database_sha256", "ct_mask_sha256")):
        raise ValueError(f"接受态时钟、组分或样品身份与模型不匹配 {checkpoint.directory}")
    if pore_split and model.get("ct_throat") != package["model"]["ct_throat"]:
        raise ValueError("接受态与输入模型的孔喉矿物、摩尔体积或容量不符")
    _write_fields(checkpoint, package, target,extended=extended,pore_split=pore_split)
    shape = tuple(manifest["shape_zyx"])[::-1]
    views = _variables(model,mapping=mapping,extended=extended,faces="applied-faces.npz" in manifest["artifacts"],
                       pore_split=pore_split)
    initial = elapsed == 0 and ref["id"] == plan["parent"]["checkpoint"]
    days = elapsed / 86400.
    label = "A0 初态 · 0 天" if initial else f"接受态 · {days:g} 天"
    if pore_split and not initial:
        label = f"接受态 · {manifest['metadata']['fluid']} · {elapsed/31557600:.7g} 年"
    if inherited:
        label=f"{inherited['backend']} 继承父态 · {days:g} 天"
    meta = dict(accepted_checkpoint=ref["id"], manifest_sha256=ref["sha256"],
                manifest_path=str(checkpoint.directory / "manifest.json"), a0_initial=initial,
                package_sha256=package["sha"], package_path=str(package["path"]), database_sha256=package["database_sha256"],
                sha256=digest(target), axis_order="ZYX", direction=direction.tolist(),
                coordinate_evidence=native.get("evidence", {}), npz_views=views)
    if mapping:
        meta["label_mapping"] = mapping
    if inherited:
        meta["inherited_backend"]=inherited["backend"]
    if archive_source:
        meta["archive_source"]=archive_source
    with catalog.transaction():
        catalog.upsert_field_set(FieldSet(id=field_id, run_id=run, name=label, title=label, stage=label,
            time_s=elapsed, path=str(target), format="npz", shape=shape, spacing=spacing.tolist(),
            origin=center.tolist(), meta=meta))
        for key, view in views.items():
            catalog.upsert_variable(VariableDescriptor(key=key, label=view["label"], unit=view["unit"],
                domain=view["domain"], shape=shape, field_set_id=field_id,
                native=view["member"] in ("pressure_Pa","mobile_concentration_mol_L"),
                source=f"{target}::{view['member']}"), run_id=run)
    return field_id
