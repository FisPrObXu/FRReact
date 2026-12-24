"""Right dock: context-sensitive properties for the selected scientific object."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QVBoxLayout, QWidget,
)

STATUS_STYLE = {
    "COMPLETED": ("已完成", "#2f855a", "#e6fffa"),
    "RUNNING": ("运行中", "#2b6cb0", "#ebf8ff"),
    "PAUSED": ("已暂停", "#b7791f", "#fffbea"),
    "CANCELLED": ("已取消", "#526070", "#edf2f7"),
    "FAILED": ("失败", "#c53030", "#fff5f5"),
    "REJECTED": ("已拒绝", "#c53030", "#fff5f5"),
    "QUEUED": ("排队中", "#805ad5", "#faf5ff"),
    "DRAFT": ("草稿", "#718096", "#f7fafc"),
    "ARCHIVED": ("已归档", "#718096", "#f7fafc"),
    "SUPERSEDED": ("被新目标替代", "#718096", "#f7fafc"),
    "PREFLIGHT": ("预检", "#805ad5", "#faf5ff"),
}


class PropertiesPanel(QWidget):
    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._build()
        self.show_empty()

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(4)
        self.title = QLabel("")
        self.title.setVisible(False)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.body = QWidget()
        self.form = QVBoxLayout(self.body)
        self.form.setContentsMargins(2, 2, 8, 2)
        self.form.setSpacing(8)
        self.form.addStretch(1)
        self.scroll.setWidget(self.body)
        outer.addWidget(self.scroll, 1)

    # ---------------------------------------------------------------- builders
    def _clear(self) -> None:
        while self.form.count():
            item = self.form.takeAt(0)
            widget = item.widget()
            if widget:
                widget.hide()
                widget.deleteLater()

    def _add(self, widget: QWidget) -> None:
        self.form.addWidget(widget)

    def _section(self, title: str, collapsed: bool = False) -> tuple[QGroupBox, QFormLayout]:
        box = QGroupBox(title)
        box.setCheckable(collapsed)
        box.setChecked(not collapsed)
        form = QFormLayout(box)
        form.setLabelAlignment(Qt.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(5)
        if collapsed:
            def toggle(checked: bool) -> None:
                for index in range(form.count()):
                    item = form.itemAt(index).widget()
                    if item:
                        item.setVisible(checked)
            box.toggled.connect(toggle)
            toggle(False)
        self._add(box)
        return box, form

    @staticmethod
    def _row(form: QFormLayout, label: str, value, hint: str = "") -> None:
        key = QLabel(label)
        key.setStyleSheet("color:#4a5568;")
        text = QLabel(str(value) if value not in (None, "") else "—")
        text.setWordWrap(True)
        text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        if hint:
            text.setToolTip(hint)
        form.addRow(key, text)

    def _status_badge(self, status: str) -> QLabel:
        label, color, background = STATUS_STYLE.get(status, (status, "#4a5568", "#edf2f7"))
        badge = QLabel(label)
        badge.setStyleSheet(
            f"color:{color}; background:{background}; border:1px solid {color}33;"
            "border-radius:8px; padding:1px 8px; font-weight:600;")
        badge.setMaximumWidth(90)
        return badge

    def _path_row(self, form: QFormLayout, label: str, path: str) -> None:
        if not path:
            return
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        text = QLabel(path)
        text.setWordWrap(True)
        text.setStyleSheet("color:#718096; font-size:11px;")
        layout.addWidget(text, 1)
        button = QPushButton("打开")
        button.setMaximumWidth(56)
        target = path.split("::")[0]
        if Path(target).exists():
            button.clicked.connect(lambda: QDesktopServices.openUrl(
                QUrl.fromLocalFile(str(Path(target).parent))))
        else:
            button.setEnabled(False)
        layout.addWidget(button)
        form.addRow(QLabel(label), container)

    # ----------------------------------------------------------------- content
    def show_empty(self) -> None:
        self.title.setText("属性")
        self._clear()
        self.form.addStretch(1)

    def show(self, kind: str, object_id: str) -> None:
        try:
            if kind in ("project","archive_project"):
                self.show_project(object_id)
            elif kind == "sample":
                self.show_sample(object_id)
            elif kind in ("revision","prepared_design"):
                self.show_revision(object_id)
            elif kind == "run":
                self.show_run(object_id)
            elif kind == "database":
                self.show_database(object_id)
            elif kind == "experiment":
                self.show_experiment(object_id)
            elif kind == "field_set":
                self.show_field_set(object_id)
            elif kind == "analysis":
                self.show_analysis(object_id)
            elif kind == "scenario":
                self.show_scenario(object_id)
            elif kind == "model":
                self.show_model(object_id)
            else:
                self.show_empty()
        except Exception as exc:  # noqa: BLE001
            self._clear()
            self._add(QLabel(f"无法显示属性：{exc}"))

    def show_project(self, project_id: str) -> None:
        project = self.context.catalog.get_project(project_id)
        if not project:
            return self.show_empty()
        self.title.setText("项目属性")
        self._clear()
        _, form = self._section("科研项目")
        self._row(form, "名称", project["title"] or project["name"])
        self._row(form, "类型", {"research": "科研项目", "synthetic": "合成演示",
                                 "sandbox": "沙盒"}.get(project["kind"], project["kind"]))
        self._row(form, "描述", project["description"])
        runs = self.context.catalog.list_runs(project_id=project_id, limit=5000)
        completed = sum(1 for run in runs if run["status"] == "COMPLETED")
        revision = self.context.project_service.latest_revision(project_id) or {}
        _, form = self._section("科研概况")
        self._row(form, "运行记录", f"{len(runs)}（已完成 {completed}）")
        self._row(form, "最新模型版本", revision.get("name", "—"))
        self._row(form, "版本指纹", (revision.get("content_hash") or "—")[:20])
        _, form = self._section("数据来源", collapsed=True)
        self._path_row(form, "项目目录", project["store_path"])
        self.form.addStretch(1)

    def show_sample(self, sample_id: str) -> None:
        rows = self.context.catalog.query("SELECT * FROM samples WHERE id=?", (sample_id,))
        if not rows:
            return self.show_empty()
        sample = dict(rows[0])
        self.title.setText("样品属性")
        self._clear()
        _, form = self._section("样品")
        self._row(form, "名称", sample["name"])
        self._row(form, "样品编号", sample_id)
        shape = json.loads(sample.get("shape_json") or "null")
        spacing = json.loads(sample.get("spacing_json") or "null")
        origin = json.loads(sample.get("origin_json") or "null")
        self._row(form, "CT 原始分辨率", " × ".join(str(v) for v in shape) if shape else "—")
        self._row(form, "体元尺寸", " × ".join(f"{v:.4g}" for v in spacing) + " m" if spacing else "—")
        self._row(form, "坐标原点", " × ".join(f"{v:.4g}" for v in origin) + " m" if origin else "—")
        _, form = self._section("来源", collapsed=True)
        self._path_row(form, "来源包", sample.get("source_path", ""))
        self.form.addStretch(1)

    def show_revision(self, revision_id: str) -> None:
        rows = self.context.catalog.query("SELECT * FROM model_revisions WHERE id=?",
                                          (revision_id,))
        if not rows:
            return self.show_empty()
        revision = dict(rows[0])
        spec = json.loads(revision.get("spec_json") or "{}")
        self.title.setText("模型版本")
        self._clear()
        _, form = self._section("版本")
        self._row(form, "名称", revision["name"])
        if revision.get("note"):
            self._row(form, "说明", revision["note"])
        self._row(form, "修订号", revision["revision"])
        self._row(form, "内容指纹", revision["content_hash"][:24] + "…")
        if spec.get("phases") and spec.get("a0"):
            runs = self.context.catalog.query(
                "SELECT grid,database_id,params_json FROM runs WHERE model_revision_id=? "
                "AND json_extract(meta_json,'$.campaign_role')='geohistory'", (revision_id,))
            if runs:
                run = runs[0]
                live = json.loads(run["params_json"])["live"]
                db = self.context.database_manager.get(run["database_id"])
                _, form = self._section("地史设置")
                self._row(form,"样品",spec.get("sample"))
                self._row(form,"材料类别",len(live["label_mapping"]["source_to_model"]))
                self._row(form,"矿物相",len(spec["phases"]))
                self._row(form,"流体阶段"," → ".join(spec["fluids"][k]["id"] for k in "GWN"))
                self._row(form,"网格",str(run["grid"])+"³")
                self._row(form,"数据库",db["title"] if db else run["database_id"])
                self._row(form,"流量",f"{live['flow_m3_s']:.9g} m³/s")
                self._row(form,"观测节点",spec["observation_stage"])
                self.form.addStretch(1)
                return
        minerals = spec.get("minerals") or []
        stages = spec.get("stages") or []
        _, form = self._section("科学配置")
        self._row(form, "矿物相", f"{len(minerals)} 个：" +
                  "、".join(str(m.get("name")) for m in minerals[:6]) if minerals else "—")
        self._row(form, "流体阶段", " → ".join(str(s.get("fluid")) for s in stages) if stages else "—")
        grid = spec.get("grid") or {}
        self._row(form, "网格", f"{grid.get('nx')} × {grid.get('ny')} × {grid.get('nz')}" if grid else "—")
        self._row(form, "孔隙率", spec.get("porosity"))
        self._row(form, "渗透率", spec.get("permeability_m2"))
        self._row(form, "水力反馈", spec.get("hydraulic_feedback"))
        _, form = self._section("完整 JSON（高级）", collapsed=True)
        text = QLabel(json.dumps(spec, ensure_ascii=False, indent=2)[:4000])
        text.setWordWrap(True)
        text.setStyleSheet("font-family: DejaVu Sans Mono; font-size:10px; color:#4a5568;")
        text.hide()
        form.addRow(text)
        self.form.addStretch(1)

    def show_run(self, run_id: str) -> None:
        run = self.context.catalog.get_run(run_id)
        if not run:
            return self.show_empty()
        self.title.setText("运行属性")
        self._clear()
        header, form = self._section("运行")
        badge = self._status_badge(str(run["status"]))
        form.addRow(QLabel("状态"), badge)
        self._row(form, "名称", run["title"] or run["name"])
        self._row(form, "类别", {"production": "正式科研", "candidate": "候选计算",
                                 "diagnostic": "诊断试验", "synthetic": "合成演示"}.get(
            run["kind"], run["kind"]))
        self._row(form, "科学目的", run["purpose"] or "—")

        _, form = self._section("科学条件")
        self._row(form, "样品", self._name_of("samples", run["sample_id"]))
        self._row(form, "模型版本", self._run_revision_label(run))
        scenario = self._scenario_label(run["scenario_id"])
        self._row(form, "科学情景", scenario)
        self._row(form, "网格分辨率", f"{run['grid']}³" if run["grid"] else "—")
        stages = self.context.catalog.stages(run_id)
        if stages:
            text = " → ".join(
                f"{row['fluid'] or row['name']}({row['temperature_C'] or '?'}°C)" for row in stages)
            self._row(form, "流体阶段", text)
        database = self._name_of("databases", run["database_id"]) if run["database_id"] else ""
        self._row(form, "热力学数据库",
                  f"{database} · {run['database_sha256'][:10]}…" if database else "未登记")
        self._row(form, "求解器", run["solver"])
        self._row(form, "软件版本", run["software_version"])

        _, form = self._section("结果与治理")
        field_sets = self.context.catalog.field_sets(run_id)
        variables = self.context.catalog.scalar(
            "SELECT COUNT(*) FROM variables v JOIN field_sets f ON f.id=v.field_set_id"
            " WHERE f.run_id=?", (run_id,), 0)
        checkpoints = self.context.catalog.checkpoints(run_id)
        self._row(form, "结果入口", f"{len(field_sets)} 个场数据集 · {variables} 个变量")
        self._row(form, "检查点", f"{len(checkpoints)} 个")
        accepted = run["accepted_s"]
        self._row(form, "模拟时间",
                  f"{float(accepted) / 31557600:.2f} yr" if accepted is not None else "—")
        self._row(form, "运行来源", "已导入" if run["source"] == "imported" else "桌面调度")
        if run["parent_run_id"] or run["parent_checkpoint"]:
            self._row(form, "父运行 / 检查点", run["parent_run_id"] or run["parent_checkpoint"])
        if run["error"]:
            error = QLabel(str(run["error"]))
            error.setWordWrap(True)
            error.setStyleSheet("color:#c53030; background:#fff5f5; padding:4px;")
            self._add(error)

        _, form = self._section("内部信息", collapsed=True)
        self._row(form, "运行编号", run_id)
        self._row(form, "身份指纹", (run["identity_hash"] or "")[:32])
        self._path_row(form, "输出目录", run["output_dir"])
        self._path_row(form, "Manifest", run["manifest_path"])
        self.form.addStretch(1)

    def show_database(self, database_id: str) -> None:
        database = self.context.database_manager.get(database_id)
        if not database:
            return self.show_empty()
        self.title.setText("数据库属性")
        self._clear()
        _, form = self._section("热力学数据库")
        self._row(form, "名称", database["title"] or database["name"])
        self._row(form, "文件", database["filename"])
        self._row(form, "版本", database["version"])
        self._row(form, "引擎", database["engine"])
        self._row(form, "SHA-256", (database["sha256"] or "—")[:28] + "…")
        self._row(form, "登记状态", "已登记" if database["registered"] else "未登记")
        _, form = self._section("内容")
        self._row(form, "元素", f"{len(database['elements'])} 个：" +
                  "、".join(database["elements"][:16]))
        self._row(form, "水溶物种", f"{len(database['species'])} 个")
        self._row(form, "矿物相", f"{len(database['minerals'])} 个：" +
                  "、".join(database["minerals"][:10]))
        _, form = self._section("文件位置", collapsed=True)
        self._path_row(form, "数据库文件", database["source_path"])
        self.form.addStretch(1)

    def show_experiment(self, experiment_id: str) -> None:
        rows = self.context.catalog.query("SELECT * FROM experiments WHERE id=?",
                                          (experiment_id,))
        if not rows:
            return self.show_empty()
        experiment = dict(rows[0])
        spec = json.loads(experiment.get("spec_json") or "{}")
        self.title.setText("实验计划")
        self._clear()
        _, form = self._section("实验计划")
        self._row(form, "名称", experiment["title"] or experiment["name"])
        self._row(form, "模型", spec.get("model"))
        self._row(form, "发布版本", spec.get("release"))
        scenarios = self.context.catalog.query(
            "SELECT * FROM desktop_scenarios WHERE experiment_id=? ORDER BY branch", (experiment_id,))
        self._row(form, "科学情景", f"{len(scenarios)} 个分支")
        for scenario in scenarios:
            self._row(form, f"分支 {scenario['branch']}", scenario["title"])
        _, form = self._section("计划文件", collapsed=True)
        self._path_row(form, "实验目录", experiment["campaign_path"])
        self.form.addStretch(1)

    def show_field_set(self, field_set_id: str) -> None:
        row = self.context.catalog.get_field_set(field_set_id)
        if not row:
            return self.show_empty()
        self.title.setText("场数据")
        self._clear()
        _, form = self._section("场数据")
        self._row(form, "名称", row["title"] or row["name"])
        self._row(form, "格式", str(row["format"]).upper())
        self._row(form, "阶段", row["stage"])
        if row["time_s"] is not None:
            self._row(form, "时间", f"{float(row['time_s']) / 31557600:.2f} yr")
        shape = json.loads(row.get("shape_json") or "null")
        spacing = json.loads(row.get("spacing_json") or "null")
        origin = json.loads(row.get("origin_json") or "null")
        self._row(form, "原生网格", " × ".join(str(v) for v in shape) if shape else "—")
        self._row(form, "体元尺寸", " × ".join(f"{v:.3g}" for v in spacing) + " m" if spacing else "—")
        self._row(form, "原点", " × ".join(f"{v:.3g}" for v in origin) + " m" if origin else "—")
        count = self.context.catalog.scalar(
            "SELECT COUNT(*) FROM variables WHERE field_set_id=?", (field_set_id,), 0)
        self._row(form, "可用变量", f"{count} 个（含派生变量）")
        _, form = self._section("路径", collapsed=True)
        self._path_row(form, "文件", row["path"])
        self.form.addStretch(1)

    def show_analysis(self, analysis_id: str) -> None:
        rows = self.context.catalog.query("SELECT * FROM analyses WHERE id=?", (analysis_id,))
        if not rows:
            return self.show_empty()
        analysis = dict(rows[0])
        self.title.setText("分析方案")
        self._clear()
        _, form = self._section("分析方案")
        self._row(form, "名称", analysis["title"] or analysis["name"])
        spec = json.loads(analysis.get("spec_json") or "{}")
        self._row(form, "操作", spec.get("operation", "—"))
        self._row(form, "变量", ", ".join(spec.get("variables") or []) or "—")
        self._row(form, "场数据集", f"{len(spec.get('field_sets') or [])} 个")
        _, form = self._section("配置（高级）", collapsed=True)
        self._row(form, "JSON", json.dumps(spec, ensure_ascii=False)[:1500])
        self.form.addStretch(1)

    def show_model(self, model_id: str) -> None:
        rows = self.context.catalog.query("SELECT * FROM models WHERE id=?", (model_id,))
        if not rows:
            return self.show_empty()
        model = dict(rows[0])
        project = self.context.catalog.get_project(model["project_id"])
        self.title.setText("模型")
        self._clear()
        _, form = self._section("模型")
        self._row(form, "名称", model["title"] or model["name"])
        self._row(form, "类型", model["kind"])
        self._row(form, "项目", project["title"] if project else model["project_id"])
        revisions = self.context.catalog.query(
            "SELECT name, revision FROM model_revisions WHERE model_id=? ORDER BY revision DESC",
            (model_id,))
        self._row(form, "版本数", len(revisions))
        if revisions:
            self._row(form, "最新版本", f"{revisions[0]['name']}（r{revisions[0]['revision']}）")
        self.form.addStretch(1)

    def show_scenario(self, scenario_id: str) -> None:
        rows = self.context.catalog.query("SELECT * FROM scenarios WHERE id=?", (scenario_id,))
        if not rows:
            return self.show_empty()
        scenario = dict(rows[0])
        spec = json.loads(scenario.get("spec_json") or "{}")
        self.title.setText("科学情景")
        self._clear()
        _, form = self._section("情景")
        self._row(form, "分支", scenario["branch"])
        self._row(form, "名称", scenario["title"] or scenario["name"])
        from .registered_design import years
        plan = spec.get("plan") or spec
        stages = plan.get("stages") or plan.get("schedule") or []
        if stages:
            self._row(form, "流体历史", " → ".join(str(t.get("fluid","—")) for t in stages))
        runs = self.context.catalog.query(
            "SELECT grid,accepted_s,params_json FROM desktop_runs WHERE scenario_id=?", (scenario_id,))
        if len(runs)==1:
            row = runs[0]
            live = json.loads(row["params_json"] or "{}").get("live") or {}
            self._row(form, "网格", row["grid"] or plan.get("grid"))
            self._row(form, "已接受", years(row["accepted_s"]))
            if live:
                self._row(form, "试算至", years(live.get("attempted_end_s")))
                self._row(form, "目标", years(live.get("target_s")))
                self._row(form, "当前阶段", live.get("fluid"))
        elif runs:
            self._row(form, "已接受", "各计算分别计时")
        self._row(form, "关联运行", f"{len(runs)} 次")
        self.form.addStretch(1)

    # ---------------------------------------------------------------- helpers
    def _name_of(self, table: str, object_id: str) -> str:
        if not object_id:
            return "—"
        rows = self.context.catalog.query(f"SELECT name, title FROM {table} WHERE id=?",
                                          (object_id,))
        if not rows:
            return object_id
        return rows[0]["title"] or rows[0]["name"]

    def _run_revision_label(self, run) -> str:
        revision_id = run["model_revision_id"]
        if not revision_id:
            return "—"
        rows = self.context.catalog.query(
            "SELECT name, title FROM model_revisions WHERE id=?", (revision_id,))
        if not rows:
            return revision_id
        return f"{rows[0]['name']} · {rows[0]['title']}"

    def _scenario_label(self, scenario_id: str) -> str:
        if not scenario_id:
            return "—"
        rows = self.context.catalog.query(
            "SELECT title FROM scenarios WHERE id=?", (scenario_id,))
        return rows[0]["title"] if rows else "—"
