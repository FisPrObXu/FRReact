"""Select a local CT baseline and append a checked G/W/N revision once."""
from hashlib import sha256
import json
from pathlib import Path

from . import geo_request as geo

ROLES = {"1":"孔隙", "2":"统一原岩", "4":"硬石膏可去充填区", "5":"黄铁矿高致密区"}
BUILDER = geo.RUNTIME_HOME/"frreact_desktop/tools/create_geohistory.py"


def request(service, project_id, revision_id):
    catalog = service.catalog
    project = catalog.get_project(project_id)
    root = Path(project["store_path"]).resolve()
    if project["kind"] != "research" or not root.is_relative_to(service.projects_dir.resolve()):
        raise ValueError("请在本机科研项目中选择 CT 基线")
    rows = [r for r in service.list_revisions(project_id) if r["id"] == revision_id]
    if len(rows) != 1 or rows[0]["revision"] != 1:
        raise ValueError("请先选择 r0001 结构基线")
    rev = rows[0]
    from .ct_archive import current_ct_spec
    ct = current_ct_spec(catalog, rev["spec"])["ct_source"]
    if ct["structure_status"] != "verified" or len(ct["class_voxel_counts"]) != 4:
        raise ValueError("所选四区方案需要完整的四类 CT 标签")
    baseline = root/"revisions"/rev["model_id"]/"r0001.json"
    data = json.loads(baseline.read_bytes())
    if data["id"] != revision_id or data["spec"] != rev["spec"] or not baseline.resolve().is_relative_to(root):
        raise ValueError("项目中的 CT 版本与当前目录不一致，请重新扫描科研存储")
    samples = catalog.query("SELECT * FROM samples WHERE project_id=? AND id=?",
                            (project_id,ct["sample_id"]))
    if len(samples) != 1:
        raise ValueError("请核对所选 CT 的样品归属")
    sample = samples[0]["name"]
    if not sample or sample in (".","..") or Path(sample).name != sample:
        raise ValueError("请核对样品编号")
    package = Path(samples[0]["source_path"])
    # The original export may have been moved to the research input store.
    if not package.is_file():
        package = geo.RUNTIME_HOME/"research/projects"/sample/"input/A_package"/package.parent.name/package.name
    if not package.is_file():
        raise ValueError("找不到此版本的原始结构包，请检查原文件位置")
    return dict(project_id=project_id, revision_id=revision_id, sample=sample, baseline=str(baseline),
                package=str(package.resolve()), digest=ct["archive_sha256"])


def save_revision(service, source, result):
    """Never substitute a different existing model or rewrite a newer working copy."""
    project, baseline = source["project_id"], source["revision_id"]
    if request(service,project,baseline) != {k:v for k,v in source.items() if k != "codes"}:
        raise ValueError("项目在检查期间已变化，请重新打开")
    sample = source["sample"]
    raw = (geo.STUDY/"specimens"/sample/"desktop-spec.json").read_bytes()
    if result["sample"] != sample or sha256(raw).hexdigest() != result["digest"]:
        raise ValueError("生成的模型与样品不匹配")
    spec = json.loads(raw)
    record = geo.reviewed(spec)
    if (record["sample"] != sample or record["initialization"]["class_map"] != source["codes"]
            or spec["ct_source"] != service.model_spec(baseline)["ct_source"]):
        raise ValueError("请核对本样品的 CT 分区与模型")
    revisions = [row for row in service.list_revisions(project)
                 if row["model_id"] == Path(source["baseline"]).parent.name]
    for row in revisions:
        if row["spec"] == spec:
            path = Path(source["baseline"]).with_name(f"r{row['revision']:04d}.json")
            stored = json.loads(path.read_bytes())
            if stored["id"] != row["id"] or stored["spec"] != spec:
                raise ValueError("已有版本与磁盘模型不符，请核对项目")
            return row["id"]
    path = Path(source["baseline"])
    if (len(revisions) != 1 or (path.parents[2]/"model.json").read_bytes() != path.read_bytes()
            or path.with_name("r0002.json").exists()):
        raise ValueError("项目已有其他版本。已保留已有模型，请核对版本列表。")
    return service.create_revision(project,revisions[0]["model_id"],spec,
                                   note="四区 G/W/N 对比 · 原生 A0 待验").id
