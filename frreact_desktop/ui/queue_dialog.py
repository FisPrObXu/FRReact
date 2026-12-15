"""Check the frozen model outside the GUI thread. Only explicit Yes submits."""
import json
import subprocess

from PySide6.QtCore import QProcess, Qt
from PySide6.QtWidgets import QDialog, QMessageBox, QProgressDialog

from ..core import experiment_queue as queue


def preview(parent, cmd):
    dialog = QProgressDialog("正在核对 CT 分区、库存和配水…", "取消", 0, 0, parent)
    dialog.setWindowTitle("入队检查")
    dialog.setWindowModality(Qt.WindowModal)
    dialog.setMinimumDuration(0)
    proc = QProcess(dialog)
    proc.finished.connect(lambda *_: dialog.accept())
    proc.errorOccurred.connect(lambda *_: dialog.accept())
    proc.start(cmd[0], cmd[1:])
    try:
        if dialog.exec() != QDialog.Accepted:
            return None
        out = bytes(proc.readAllStandardOutput()).decode(errors="replace").strip()
        err = bytes(proc.readAllStandardError()).decode(errors="replace").strip()
        if proc.exitCode() or not out or proc.exitStatus() != QProcess.NormalExit:
            raise ValueError((err or out or proc.errorString())[-600:])
        return json.loads(out.splitlines()[-1])
    finally:
        if proc.state() != QProcess.NotRunning:
            proc.kill()
            proc.waitForFinished(3000)
        dialog.deleteLater()


def join(page, run):
    context = page.context
    key = run["id"]
    try:
        params = context.catalog.run_params(key)
        result = params.get("dispatch") or preview(page, queue.preview_command(context, key))
        if not result:
            return
        general = result.get("route") == "experiment"
        request = params["request"] if general else queue.verified(result["key"])["request"]
        model = params["request"]["spec"]
        details = []
        for row in model["materials"]:
            if row["material_kind"] == "dense" or not row.get("flow_enabled", True):
                flow = f"K = {row['permeability_m2']:.5g} m²" if row.get("flow_enabled", True) else "关闭导流"
                details.append(f"CT {row['label']} 区  {flow} · 化学接触{row['hydraulic_domain']}")
        stages = " → ".join(f"{s['fluid']} ({s['duration_s']/86400:g} 天)" for s in model["stages"]) if general else "G → W → N    100 + 500 + 100 年"
        scope = "独立实验" if general else f"{result['rows']} 行观测资料"
        message = "\n".join([
            f"{request['title']}    ·    样品来源 {result['sample']}",
            f"{model['ct_source']['roi_id']}    ·    {len(model['minerals'])} 相    ·    {scope}",
            *details,
            stages,
            "PETSc + PhreeqcRM    ·    30 MPI 进程，5 组",
            "前序任务结束后，按本次模型建立 A0，独立读回通过后自动开始计算。",
            "确认加入计算队列？"])
        if QMessageBox.question(page, "加入计算队列", message, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return
        complete = queue.confirm(context, key, result)
        context.changed()
        page.refresh()
        page.select_runs([key])
        if not complete:
            QMessageBox.warning(page, "提交回执超时", "已保留凭据，请刷新核对准备服务状态。")
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        QMessageBox.warning(page, "入队未完成", str(exc))
