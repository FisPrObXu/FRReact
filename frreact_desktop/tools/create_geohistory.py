"""Build a four-domain G/W/N input from an imported CT baseline, without queuing it."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def create(request, specimens):
    """Verify the source again, stage all files, then publish one immutable input."""
    import numpy as np
    from frreact_desktop.core.ct_archive import read_ct_archive
    from frreact_desktop.core.object_model import scientific_hash
    from prepare_49r import build_four_zone, ROOT, read, sha256_file

    def ref(path, digest=None):
        return dict(path=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                    sha256=digest or sha256_file(path))

    baseline = Path(request["baseline"]).resolve()
    project_path = baseline.parents[2]/"project.json"
    project = read(project_path)
    base = read(baseline)
    spec = base["spec"]
    ct = spec["ct_source"]
    require(project["kind"] == "research" and project["id"] == request["project_id"]
            and base["id"] == request["revision_id"] and base["revision"] == 1
            and base["model_id"] == baseline.parent.name and baseline.name == "r0001.json"
            and base["content_hash"] == scientific_hash(spec)
            and ct["archive_sha256"] == request["digest"] and not spec.get("stages"),
            "请重新选择当前项目的原始 CT 基线")
    codes = request["codes"]
    require(len(codes) == 4 and set(codes) == set(ct["class_voxel_counts"])
            and set(codes.values()) == {"1","2","4","5"}, "请为四个 CT 区分别指定不同材料")
    sample = request["sample"]
    require(sample and Path(sample).name == sample and sample not in (".",".."), "样品名无效")
    dest = specimens/sample
    require(not dest.is_symlink(), "样品目录不能是链接")
    require(not dest.exists() or (dest/"desktop-spec.json").is_file(),
            "样品已存在其他输入，请核对项目和样品编号")
    package = Path(request["package"]).resolve()
    info = read_ct_archive(package)
    identity = info.manifest.get("identity", {}) | info.metadata.get("identity", {})
    receipt = json.loads(json.dumps(info.receipt()))
    require(info.digest == ct["archive_sha256"] and receipt["status"] == "verified"
            and sample == identity.get("project_name") and identity.get("roi_id") == ct["roi_id"]
            and list(info.shape_zyx) == ct["native_shape_zyx"] == [300]*3
            and receipt["coordinate_frame"] == ct["coordinate_frame"]
            and info.arrays["rock_phase_labels"]["counts"] == ct["class_voxel_counts"],
            "原包与样品、ROI、坐标或标签不一致，四区方案需要 300³ 原生体素")
    require("pore_candidate" in info.arrays, "请核对结构包内孔隙候选层")
    # Revalidation above covers immutable baselines created by older importers.
    spec = dict(spec, ct_source=dict(ct, structure_status=receipt["status"]))
    with ZipFile(package) as z:
        require(z.testzip() is None, "结构包 CRC 核对失败")
        def raw(name):
            item = info.arrays[name]
            data = z.read(item["member"])
            require(item["dtype"] == "uint8" and sha256(data).hexdigest() == item["sha256"],
                    "CT 数组类型或摘要不符")
            return np.frombuffer(data,dtype="u1").reshape(info.shape_zyx)
        labels = raw("rock_phase_labels")
        pore = next(int(code) for code,slot in codes.items() if slot == "1")
        require(np.array_equal(raw("pore_candidate"),labels == pore), "所选孔隙区与原始孔隙层不符")
    with TemporaryDirectory(dir=specimens, prefix=".gwn-") as tmp:
        stage = Path(tmp)/"input"
        stage.mkdir()
        def save(name, value):
            blob = value if isinstance(value,bytes) else (
                json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
            (stage/name).write_bytes(blob)
            return ref(dest/name,sha256(blob).hexdigest())
        source = dict(archive=ref(package,info.digest), checksummed=info.checks["verified_members"],
                      crc=info.checks["zip_members"], native=save("rock_phase_labels.uint8.raw",labels.tobytes()),
                      counts=ct["class_voxel_counts"], revision=ref(baseline))
        build_four_zone(spec,labels,source,sample,ref(project_path),codes,save)
        result = sha256_file(stage/"desktop-spec.json")
        if dest.exists():
            for p in stage.iterdir():
                target = dest/p.name
                require(not target.is_symlink() and target.is_file() and sha256_file(target) == sha256_file(p),
                        "已有同名样品的模型或来源不同。已保留原方案，请核对 CT 和四区映射。")
        else:
            stage.rename(dest)
    return dict(sample=sample,digest=result)


if __name__ == "__main__":
    from submit_geohistory import environment, ROOT
    environment()
    os.nice(12)
    specimens = ROOT/"var/optional/registered/specimens"
    sys.path.insert(0,str(specimens))
    try:
        print(json.dumps(create(json.loads(sys.argv[1]),specimens),ensure_ascii=False))
    except Exception as err:
        raise SystemExit(str(err)) from err
