"""Evidence-based labels for records without a database or spatial field."""
import json
from .object_model import stable_id


def missing_database(row):
    meta = json.loads(row["meta_json"] or "{}")
    if meta.get("imported_ct_package"):
        return "不适用", "CT 结构导入，无热力学求解"
    if meta.get("run_type") in ("flow", "basic_analysis"):
        return "不适用", "水力或结构分析，无热力学求解"
    known = ("v200_imported_roi", "v200_roi_structure", "v200_face_adjacency_network",
             "v200_sem_observation", "v200_lbm_preparation", "v200_pnm_cylinder_test",
             "v250_native_structure", "v250_darcy_history_input", "v250_darcy_spatial_heat",
             "v250_darcy_native_figure")
    if meta.get("run_type")=="analysis" and any(
            row["scenario_id"]==stable_id("scn",row["project_id"],k) for k in known):
        return "不适用", "观测、结构或流场处理，无热力学求解"
    return "来源待核", "运行清单未提供可确认的热力学数据库"


def field_note(row):
    meta = json.loads(row["meta_json"] or "{}")
    if meta.get("field_issue"):
        return meta["field_issue"]
    if row["scenario_id"]==stable_id("scn",row["project_id"],"v200_sem_observation"):
        return "二维 SEM 观测，原图见附件"
    if row["scenario_id"]==stable_id("scn",row["project_id"],"v200_pnm_cylinder_test"):
        return "网络数据，无对应的三维规则网格"
    if meta.get("run_type")=="flow":
        return "当前收据未提供可核验的三维网格场"
    return "暂无可读取的空间场"


