"""Experiment Designer: factor matrix, preflight preview, authorised submission."""
from __future__ import annotations

import json
import threading
from uuid import uuid4

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .registered_design import RegisteredDesign
from .job_settings import JobSettings
from .authoring import cell, read_schedule, show_schedule, FactorValues, Numbers
from ..core.geological_model import is_preparation
from ..core.authoring import mpi_defaults
from ..core.experiments import (
    MAX_VARIANTS, build_variants, factor_catalog, preview, request_from_variant,
)
from ..core.object_model import Experiment, Scenario, stable_id, utc_now


class ExperimentDesignerPage(QWidget):
    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._preview = None
        self._variants = []
        self._generation = 0
        self._saved_matrix = None
        self._build()
        context.projectChanged.connect(self.select_project)
        context.catalogChanged.connect(self.refresh_design)
        self._reload_projects()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = self.heading = QLabel("实验设计器")
        title.setStyleSheet("font-size:16px; font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(QLabel("项目"))
        self.project_combo = QComboBox()
        self.project_combo.setMinimumWidth(170)
        header.addWidget(self.project_combo)
        header.addWidget(QLabel("基础模型"))
        self.revision_combo = QComboBox()
        self.revision_combo.setMinimumWidth(220)
        header.addWidget(self.revision_combo)
        self.mode = QComboBox()
        self.mode.addItem("已存方案", "history")
        self.mode.addItem("设计实验", "matrix")
        header.addWidget(self.mode)
        self.edit_button = QPushButton("编辑基础模型")
        self.edit_button.clicked.connect(lambda: self.context.open_tab("model", {
            "revision_id": self.revision_combo.currentData(), "project_id": self.project_combo.currentData()}))
        header.addWidget(self.edit_button)
        self.history_button = QPushButton("打开已存方案")
        self.history_button.clicked.connect(self._open_prepared)
        header.addWidget(self.history_button)
        self.execute_check = QCheckBox("合成项目中直接运行沙盒求解器")
        self.execute_check.setChecked(True)
        header.addWidget(self.execute_check)
        layout.addLayout(header)

        self.registered = RegisteredDesign(self.context)
        layout.addWidget(self.registered, 1)
        self.matrix = QWidget()
        layout.addWidget(self.matrix, 1)
        layout = QVBoxLayout(self.matrix)
        layout.setContentsMargins(0,0,0,0)
        self.job = JobSettings()
        self.job.changed.connect(self.clear)
        layout.addWidget(self.job)
        actions = QHBoxLayout()
        self.schedule_title = QLabel("实验阶段")
        actions.addWidget(self.schedule_title)
        actions.addStretch()
        for title, code in (("添加阶段", "add"), ("移除阶段", "remove"), ("上移", -1), ("下移", 1),
                            ("恢复模型设置", "reset")):
            button = QPushButton(title)
            button.clicked.connect(lambda _, action=code: self._change_schedule(action))
            actions.addWidget(button)
        layout.addLayout(actions)
        self.schedule = QTableWidget(0, 5)
        self.schedule.setHorizontalHeaderLabels(["边界配方", "温度 °C", "历时", "输运步数", "单位"])
        self.schedule.horizontalHeader().moveSection(4, 3)
        self.schedule.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for j in (1, 2, 3):
            self.schedule.setItemDelegateForColumn(j, Numbers(self.schedule))
        self.schedule.setMaximumHeight(184)
        layout.addWidget(self.schedule)
        body = QHBoxLayout()
        factors_box = QWidget()
        factors_layout = QVBoxLayout(factors_box)
        factors_layout.setContentsMargins(0, 0, 0, 0)
        self.factor_table = QTableWidget(0, 4)
        self.factor_table.setHorizontalHeaderLabels(["对比", "参数", "沿用值 / 已勾选的对比值", ""])
        self.factor_table.setColumnWidth(0, 44)
        self.factor_table.setColumnWidth(3, 64)
        self.factor_table.verticalHeader().setVisible(False)
        self.factor_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.factor_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        factors_layout.addWidget(self.factor_table, 1)
        self.build_button = QPushButton("生成方案并检查")
        self.build_button.setStyleSheet(
            "QPushButton{background:#2b6cb0;color:white;padding:6px;border-radius:4px;}")
        factors_layout.addWidget(self.build_button)
        factors_box.setMinimumWidth(380)
        body.addWidget(factors_box, 2)

        preview_box = QWidget()
        preview_layout = QVBoxLayout(preview_box)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("color:#4a5568;")
        preview_layout.addWidget(self.summary)
        self.preview_table = QTableWidget(0, 8)
        self.preview_table.setHorizontalHeaderLabels(
            ["任务名称", "数据库", "求解器", "网格", "流体阶段", "复用", "预计耗时",
             "状态 / 问题"])
        self.preview_table.verticalHeader().setVisible(False)
        self.preview_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.preview_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.preview_table.horizontalHeader().setSectionResizeMode(7, QHeaderView.Stretch)
        preview_layout.addWidget(self.preview_table, 1)
        buttons = QHBoxLayout()
        self.export_button = QPushButton("保存输入 JSON")
        self.export_button.clicked.connect(self._export_inputs)
        self.export_button.setEnabled(False)
        buttons.addWidget(self.export_button)
        self.submit_button = QPushButton("登记计算请求")
        self.submit_button.setEnabled(False)
        self.cancel_button = QPushButton("清空预览")
        self.delete_design = QPushButton("删除实验矩阵…")
        self.delete_design.hide()
        self.delete_design.clicked.connect(self._delete_matrix)
        buttons.addWidget(self.submit_button)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.delete_design)
        buttons.addStretch(1)
        preview_layout.addLayout(buttons)
        body.addWidget(preview_box, 3)
        layout.addLayout(body, 1)


        self.schedule.itemChanged.connect(self._stage_changed)
        self.project_combo.currentIndexChanged.connect(self._reload_revisions)
        self.revision_combo.currentIndexChanged.connect(self._revision_changed)
        self.mode.currentIndexChanged.connect(self._display_design)
        self.factor_table.itemChanged.connect(self._factor_changed)
        self.build_button.clicked.connect(self.build_preview)
        self.submit_button.clicked.connect(self.submit)
        self.cancel_button.clicked.connect(self.clear)

    # ------------------------------------------------------------------ data
    def _reload_projects(self) -> None:
        current = self.context.project_combo_choices()
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        for project_id, label in current:
            self.project_combo.addItem(label, project_id)
        index = self.project_combo.findData(self.context.current_project_id)
        if index >= 0:
            self.project_combo.setCurrentIndex(index)
        self.project_combo.blockSignals(False)
        self._reload_revisions()

    def select_project(self, project_id):
        idx = self.project_combo.findData(project_id)
        if idx < 0:
            self._reload_projects()
            idx = self.project_combo.findData(project_id)
        if idx >= 0:
            if self.project_combo.currentIndex()==idx and not self.registered.isHidden():
                self._reload_revisions()
            else:
                self.project_combo.setCurrentIndex(idx)

    def refresh_design(self):
        project = self.project_combo.currentData()
        if [self.project_combo.itemData(i) for i in range(self.project_combo.count())] != [
                k for k,_ in self.context.project_combo_choices()]:
            self._reload_projects()
            self.select_project(project)
        elif self.entry:
            self._reload_revisions()
        elif self._saved_matrix:
            key, rows = self._saved_matrix
            if not self.context.catalog.scalar("SELECT 1 FROM desktop_experiments WHERE id=?", (key,)):
                self._revision_changed()
            elif rows != self._saved_rows(key):
                self.restore_experiment(key)

    def _saved_rows(self, key):
        return tuple(r["title"] for r in self.context.catalog.query(
            "SELECT title FROM desktop_scenarios WHERE experiment_id=? ORDER BY id", (key,)))

    def _delete_matrix(self):
        if self._saved_matrix:
            from .remove_dialog import confirm_design_delete
            confirm_design_delete(self, self.context, [("experiment", self._saved_matrix[0])])

    def _reload_revisions(self) -> None:
        project_id = self.project_combo.currentData()
        self.revision_combo.blockSignals(True)
        self.revision_combo.clear()
        self.revision_ct = {}
        for revision in self.context.project_service.list_revisions(str(project_id or "")):
            ct = (revision.get("spec") or {}).get("ct_source") or {}
            roi = ct.get("roi_id")
            self.revision_ct[revision["id"]] = (ct.get("archive_sha256"),roi)
            suffix = f" · {roi}" if roi else ""
            self.revision_combo.addItem(
                f"{revision['name']}{suffix} · {revision['title']}", revision["id"])
        runs = self.context.catalog.list_runs(project_id=project_id, observations=False) if project_id else []
        self.entry = next((r for r in runs if json.loads(r["meta_json"] or "{}").get("campaign_role")=="geohistory"),None)
        if self.entry:
            self.revision_combo.setCurrentIndex(self.revision_combo.findData(self.entry["model_revision_id"]))
        self.revision_combo.setEnabled(not self.entry)
        self.prepared = []
        if not self.entry:
            for i in range(self.revision_combo.count()):
                revision_id = self.revision_combo.itemData(i)
                if is_preparation(self.context.project_service.model_spec(revision_id)):
                    self.prepared.append(revision_id)
        self.revision_combo.blockSignals(False)
        self._revision_changed()

    def _open_prepared(self):
        if len(self.matching)==1:
            self.select_revision(self.matching[0])
        elif self.matching:
            from PySide6.QtWidgets import QInputDialog
            names = [self.revision_combo.itemText(self.revision_combo.findData(k)) for k in self.matching]
            label,ok = QInputDialog.getItem(self,"地史方案","基础模型",names,0,False)
            if ok:
                self.select_revision(self.matching[names.index(label)])

    def select_revision(self, revision_id):
        index = self.revision_combo.findData(revision_id)
        if index < 0 and not self.entry:
            self._reload_revisions()
            index = self.revision_combo.findData(revision_id)
        if index >= 0 and not self.entry:
            self.revision_combo.setCurrentIndex(index)
            self.mode.setCurrentIndex(0)

    def restore_experiment(self, experiment_id, scenario_id=""):
        row = self.context.catalog.scalar(
            "SELECT spec_json FROM desktop_experiments WHERE id=? AND project_id=?",
            (experiment_id, self.project_combo.currentData()))
        plan = json.loads(row or "{}")
        if self.entry or not plan.get("revision_id") or "stages" not in plan:
            return
        self.select_revision(plan["revision_id"])
        if self.revision_combo.currentData() != plan["revision_id"]:
            return
        if is_preparation(self.spec):
            self.mode.setCurrentIndex(1)
        self._load_job(plan.get("job"))
        show_schedule(self.schedule, self.spec | {"stages": plan["stages"]}, self._stage_changed)
        self._reload_factors()
        self._stage_changed()
        for i in range(self.factor_table.rowCount()):
            check = self.factor_table.item(i, 0)
            values = plan.get("factors", {}).get(check.data(Qt.UserRole))
            if values:
                self._put_values(i, values)
                check.setCheckState(Qt.Checked)
        self.clear()
        self._saved_matrix = (experiment_id, self._saved_rows(experiment_id))
        self.delete_design.show()
        self._saved_factors = self._selected_factors()
        self._saved_prefix = (plan.get("job") or {}).get("title", "")
        if scenario_id:
            label = self.context.catalog.scalar("SELECT title FROM desktop_scenarios WHERE id=? AND experiment_id=?",
                                                (scenario_id, experiment_id))
            self.summary.setText(label or "")

    def _revision_changed(self):
        self._saved_matrix = None
        self.delete_design.hide()
        revision_id = self.revision_combo.currentData()
        self.spec = self.context.project_service.model_spec(revision_id) if revision_id else {}
        self.matching = [key for key in self.prepared
                         if self.revision_ct[key] == self.revision_ct.get(revision_id)]
        self.mode.blockSignals(True)
        self.mode.setCurrentIndex(0)
        self.mode.blockSignals(False)
        self.mode.setVisible(not self.entry and is_preparation(self.spec))
        self._display_design()
        if not self.entry:
            self._load_job()
            show_schedule(self.schedule, self.spec, self._stage_changed)
            self._reload_factors()

    def _load_job(self, settings=None):
        project = self.context.catalog.get_project(self.project_combo.currentData())
        name = self.project_combo.currentText() + " · " + self.revision_combo.currentText().split(" · ")[0]
        defaults = mpi_defaults(self.context.catalog, self.revision_combo.currentData(), self.spec)
        self.job.load(name, settings or defaults, research=bool(project and project["kind"] == "research"))

    def _display_design(self):
        self.clear()
        draft = is_preparation(self.spec) and self.mode.currentData()=="history"
        history = bool(self.entry or draft)
        self.heading.setText("实验设计器 · " + ("正式方案" if self.entry else "待登记方案" if draft else "实验阶段与对比参数"))
        self.history_button.setVisible(bool(self.matching) and not history and not is_preparation(self.spec))
        self.matrix.setVisible(not history)
        self.registered.setVisible(history)
        project = self.context.catalog.get_project(self.project_combo.currentData())
        self.edit_button.setVisible(not history)
        title = "实验阶段 · 取自基础模型" if self.spec.get("stages") else "请先在基础模型中设置分区和配方"
        sources = self.spec.get("parameter_sources") or []
        if sources:
            source = sources[-1]
            origin = self.context.catalog.scalar(
                "SELECT COALESCE(NULLIF(p.title,''),p.name) FROM projects p JOIN models m ON m.project_id=p.id "
                "JOIN model_revisions v ON v.model_id=m.id WHERE v.id=?", (source.get("revision_id"),))
            if origin:
                title += "   |   模型上次复制自 " + origin
        self.base_heading = title
        self.schedule_title.setText(title)
        self.execute_check.setVisible(bool(not history and project and project["kind"] in ("synthetic","sandbox")))
        if self.entry:
            self.registered.show_run(self.entry)
        elif draft:
            self.registered.show_preparation(self.revision_combo.currentData(),self.spec)

    def _reload_factors(self):
        catalog = factor_catalog(self.context.database_manager.list())
        self.factor_options = {}
        self.factor_table.setRowCount(0)
        stages = read_schedule(self.schedule)
        ct = self.spec.get("ct_source")
        for key, factor in catalog.items():
            if ct and key in ("rock", "inventory"):
                continue
            values = factor.values
            if key == "temperature":
                values = [[str(s.get("temperature_C") or 0) for s in stages]] if stages else []
            if key == "fluids":
                values = [[s["fluid"] for s in stages]] if stages else []
                self.factor_options[key] = list(dict.fromkeys([*self.spec.get("solutions", {}),
                                                             *(s["fluid"] for s in stages)]))
            elif key in ("feedback", "database", "boundary", "rock"):
                self.factor_options[key] = values
            if key == "flow":
                q = (self.spec.get("boundary") or {}).get("inlet_flow_m3_s")
                values = [str(q)] if q else []
            row = self.factor_table.rowCount()
            self.factor_table.insertRow(row)
            check = cell("", False)
            check.setFlags(check.flags() | Qt.ItemIsUserCheckable)
            check.setCheckState(Qt.Unchecked)
            check.setData(Qt.UserRole, key)
            self.factor_table.setItem(row, 0, check)
            self.factor_table.setItem(row, 1, cell(factor.label, False))
            self._put_values(row, values)
            button = QPushButton("设置…")
            button.clicked.connect(lambda _, i=row: self._edit_values(i))
            self.factor_table.setCellWidget(row, 3, button)

    def _put_values(self, row, values):
        item = cell("", False)
        item.setData(Qt.UserRole, values)
        self.factor_table.setItem(row, 2, item)
        self._display_factor(row)

    def _factor_changed(self, item):
        self.clear()
        if item.column() == 0 and self.factor_table.item(item.row(), 2):
            self._display_factor(item.row())

    def _display_factor(self, row):
        check = self.factor_table.item(row, 0)
        key = check.data(Qt.UserRole)
        item = self.factor_table.item(row, 2)
        values = item.data(Qt.UserRole) or []
        if check.checkState() == Qt.Checked:
            shown = "  /  ".join(" → ".join(map(str, v)) if isinstance(v, list) else str(v) for v in values)
            shown = shown or "待设置"
        else:
            spec = self.spec
            boundary = spec.get("boundary") or {}
            grid = spec.get("grid") or {}
            if key in ("temperature", "fluids"):
                field = "temperature_C" if key == "temperature" else "fluid"
                shown = " → ".join(str(s.get(field, "")) for s in read_schedule(self.schedule))
                if key == "temperature" and shown:
                    shown += " °C"
            elif key == "database":
                shown = self._database_name(spec.get("database_id")) if spec.get("database_id") else "—"
            elif key == "pressure":
                p = spec.get("pressure_Pa")
                shown = f"{float(p)/1e6:g} MPa" if p is not None else "—"
            else:
                shown = {
                    "grid": " × ".join(str(grid.get(k, grid.get("nx", "—"))) for k in ("nx", "ny", "nz")),
                    "flow": boundary.get("inlet_flow_m3_s") if boundary.get("mode") != "pressure" else "—",
                    "boundary": boundary.get("mode"), "feedback": spec.get("hydraulic_feedback"),
                    "duration": "1 ×", "inventory": "1 ×", "rock": (spec.get("rock") or {}).get("name")
                    if isinstance(spec.get("rock"), dict) else spec.get("rock"),
                }.get(key)
        with QSignalBlocker(self.factor_table):
            item.setText(str(shown) if shown is not None else "—")
            item.setToolTip(item.text())

    def _edit_values(self, i):
        check = self.factor_table.item(i, 0)
        key = check.data(Qt.UserRole)
        title = self.factor_table.item(i, 1).text() + (" Pa" if key == "pressure" else "")
        dialog = FactorValues(self, title, key,
                              self.factor_options.get(key), self.factor_table.item(i, 2).data(Qt.UserRole))
        if dialog.exec() == QDialog.Accepted:
            self._put_values(i, dialog.values)
            check.setCheckState(Qt.Checked if dialog.values else Qt.Unchecked)
            self.clear()

    def _stage_changed(self, *_):
        self.clear()
        if not hasattr(self, "factor_options"):
            return
        if any(self.schedule.item(i, 1) is None for i in range(self.schedule.rowCount())):
            return
        stages = read_schedule(self.schedule)
        self.schedule_title.setText(self.base_heading if stages == self.spec.get("stages")
                                    else "实验阶段 · 本次已修改")
        for i in range(self.factor_table.rowCount()):
            check = self.factor_table.item(i, 0)
            if check and check.checkState() != Qt.Checked:
                key = check.data(Qt.UserRole)
                if key in ("temperature", "fluids"):
                    field = "fluid" if key == "fluids" else "temperature_C"
                    self._put_values(i, [[str(s.get(field, "")) for s in stages]] if stages else [])

    def _change_schedule(self, action):
        stages = read_schedule(self.schedule)
        i = self.schedule.currentRow()
        if action == "add":
            stages.append(dict(stages[i]) if stages else dict(fluid="", temperature_C=None, duration_s=None))
            i = len(stages) - 1
        elif action == "remove" and i >= 0:
            stages.pop(i)
        elif action in (-1, 1) and i >= 0 and 0 <= i + action < len(stages):
            stages.insert(i + action, stages.pop(i))
            i += action
        elif action == "reset":
            stages = self.spec.get("stages", [])
        else:
            return
        show_schedule(self.schedule, self.spec | {"stages": stages}, self._stage_changed)
        self._stage_changed()
        self.schedule.setCurrentCell(min(i, len(stages) - 1), 0)
        for i in range(self.factor_table.rowCount()):
            key = self.factor_table.item(i, 0).data(Qt.UserRole)
            if key in ("temperature", "fluids"):
                self.factor_table.item(i, 0).setCheckState(Qt.Unchecked)
                field = "fluid" if key == "fluids" else "temperature_C"
                self._put_values(i, [[str(s.get(field) or "") for s in stages]] if stages else [])
        self.clear()

    def _export_inputs(self):
        if not self._preview:
            return
        try:
            inputs = self._inputs()
            paths = [self.context.compute.archive_input(request) for request in inputs]
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "保存输入", str(error))
            return
        self.summary.setText(f"已保存 {len(paths)} 份输入 · {paths[0] if len(paths) == 1 else paths[0].parent}")
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)

    def _inputs(self):
        result = []
        for variant, row in zip(self._variants, self._preview.rows):
            if row.failures:
                continue
            req = request_from_variant(self.project_combo.currentData(), self.revision_combo.currentData(), variant)
            if self.context.compute.identity(req)[0] != row.identity:
                raise ValueError("版本或数据库已变更，请重新检查")
            result.append(req)
        if not result:
            raise ValueError("没有通过检查的输入")
        return result

    # --------------------------------------------------------------- preview
    def _selected_factors(self) -> dict[str, list]:
        factors = {}
        for row in range(self.factor_table.rowCount()):
            check = self.factor_table.item(row, 0)
            if not check or check.checkState() != Qt.Checked:
                continue
            values_item = self.factor_table.item(row, 2)
            key = str(check.data(Qt.UserRole))
            if values_item and values_item.data(Qt.UserRole) is not None:
                values = values_item.data(Qt.UserRole)
                if not values:
                    raise ValueError("请设置" + self.factor_table.item(row, 1).text())
                factors[key] = values
                continue
            text = (values_item.text() if values_item else "").replace("，", ",").replace("；", ";")
            if key not in ("temperature", "fluids"):
                text = text.replace(",", ";")
            values = [value.strip() for value in text.split(";") if value.strip()]
            if values:
                factors[key] = values
        return factors

    def build_preview(self) -> None:
        if not self.registered.isHidden():
            return
        if not self.revision_combo.currentData():
            QMessageBox.information(self, "缺少模型", "请先选择或创建模型版本。")
            return
        spec = self.context.project_service.model_spec(str(self.revision_combo.currentData()))
        if spec != self.spec:
            self._revision_changed()
            QMessageBox.information(self, "基础模型已变更", "已重新载入，请核对实验阶段。")
            return
        if not spec or not spec.get("stages") or not self.schedule.rowCount():
            QMessageBox.information(self, "缺少阶段", "请设置基础模型的配方和实验阶段。")
            return
        spec = dict(spec, stages=read_schedule(self.schedule))
        try:
            factors = self._selected_factors()
            variants = build_variants(spec, factors,
                                      self.context.database_manager.list())
            if self._saved_matrix and factors == self._saved_factors and len(variants) > 1:
                # Keep the saved subset when editing the title, MPI settings or stage table.
                prefix = self._saved_prefix + " · " if self._saved_prefix else ""
                names = set(self._saved_matrix[1])
                variants = [v for v in variants if prefix + v.label in names]
                if not variants:
                    raise ValueError("没有保留的方案。请重新选择对比参数。")
        except (KeyError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "请检查实验参数与组合数量", str(exc))
            return
        if len(variants) > MAX_VARIANTS:
            QMessageBox.warning(self, "实验矩阵过大",
                                f"共 {len(variants)} 个方案，超过上限 {MAX_VARIANTS}。")
            return
        self.clear()
        token = self._generation
        work_items = [v for v in variants if v.spec.get("grid") != spec.get("grid")
                      and v.spec.get("ct_source") and any(m.get("initial_state") == "reopened"
                      for m in v.spec.get("materials", []))]
        if not work_items:
            self._show_preview(variants)
            return
        field = self.context.catalog.get_field_set(spec["ct_source"].get("field_set_id", ""))
        if not field:
            QMessageBox.warning(self, "变更网格", "请核对目标 CT 的标签来源")
            return
        meta = json.loads(field["meta_json"])

        def work(progress, cancelled):
            from ..core.authoring import aperture_key, calculate_apertures
            from ..core.object_model import scientific_hash
            cache = {}
            for i, variant in enumerate(work_items):
                if cancelled():
                    return None
                key = scientific_hash(aperture_key(variant.spec))
                if key not in cache:
                    progress(int(i * 100 / len(work_items)), "按目标网格重算孔喉")
                    cache[key] = calculate_apertures(variant.spec, meta)
                variant.spec["apertures"] = cache[key]
                for m in variant.spec["materials"]:
                    if m["label"] in cache[key]["fractions"]:
                        m["throat_fraction"] = cache[key]["fractions"][m["label"]]
                variant.identity_hash = scientific_hash(variant.spec)
            return variants

        def done(result):
            if token == self._generation and result:
                self._show_preview(result)

        def error(message):
            if token == self._generation:
                self.summary.setText(message.splitlines()[0])

        tasks = getattr(self.context, "tasks", None)
        if tasks:
            self.summary.setText("正在核对目标网格与孔喉")
            tasks.run("实验网格", work, on_result=done, on_error=error)
        else:
            try:
                done(work(lambda *args: None, lambda: False))
            except (KeyError, OSError, ValueError) as exc:
                error(str(exc))

    def _show_preview(self, variants):
        settings = self.job.values()
        include_factors = len(variants) > 1 or bool(self._saved_matrix and self._selected_factors())
        for v in variants:
            v.label = settings["title"] + (" · " + v.label if include_factors else "")
            v.mpi_ranks = settings["mpi_ranks"]
            v.component_groups = settings["component_groups"]
        self._variants = variants
        self._preview = preview(self.context.compute, str(self.project_combo.currentData()),
                                str(self.revision_combo.currentData()), variants)
        self._fill_preview()
        self.export_button.setEnabled(self._preview.runnable + self._preview.reusable > 0)
        self.submit_button.setEnabled(self._preview.runnable > 0)

    def _fill_preview(self) -> None:
        assert self._preview is not None
        self.preview_table.setRowCount(0)
        self.preview_table.setColumnHidden(6, bool(self.spec.get("ct_source")))
        for row in self._preview.rows:
            index = self.preview_table.rowCount()
            self.preview_table.insertRow(index)
            self.preview_table.setItem(index, 0, QTableWidgetItem(row.label))
            self.preview_table.item(index, 0).setToolTip(row.label)
            self.preview_table.setItem(index, 1, QTableWidgetItem(self._database_name(row.database)))
            request_solver = "PhreeqcRM + native G1"
            self.preview_table.setItem(index, 2, QTableWidgetItem(request_solver))
            self.preview_table.setItem(index, 3, QTableWidgetItem(str(row.grid)))
            self.preview_table.setItem(index, 4, QTableWidgetItem(row.fluids))
            self.preview_table.setItem(index, 5, QTableWidgetItem(
                "可复用" if row.duplicate else "—"))
            self.preview_table.setItem(index, 6, QTableWidgetItem(
                f"{row.estimated_seconds / 60:.1f} min" if row.estimated_seconds else "—"))
            issues = row.failures + [message for message in row.warnings if not message.startswith("运行权限")]
            state = "可提交" if row.approved else ("复用已有结果" if row.duplicate else "受阻")
            waiting = row.approved and any(c.key == "waiting" for c in row.preflight.warnings)
            item = QTableWidgetItem("可登记 · 等待资源" if waiting else
                                    (f"{state}：{'；'.join(issues)}" if issues else state))
            if row.failures:
                from PySide6.QtGui import QColor

                item.setForeground(QColor("#c53030"))
            item.setToolTip("\n".join(issues))
            self.preview_table.setItem(index, 7, item)
            self.preview_table.item(index, 4).setToolTip(row.fluids)
        summary = self._preview.summary_text()
        if self.spec.get("ct_source"):
            summary = summary.split("；")[0]
        if self._variants and self._variants[0].mpi_ranks:
            summary += f"   |   每项申请 {self._variants[0].mpi_ranks} MPI 进程 · {self._variants[0].component_groups} 组"
        self.summary.setText(summary)

    def _database_name(self, database_id: str) -> str:
        database = self.context.database_manager.get(database_id)
        return (database["title"] or database["name"]) if database else (database_id or "—")

    # -------------------------------------------------------------- submission
    def submit(self) -> None:
        if not self.registered.isHidden() or not self._preview or not self._variants:
            return
        runnable = [row for row in self._preview.rows if row.approved]
        reusable = [row for row in self._preview.rows if row.duplicate]
        if not runnable:
            QMessageBox.information(self, "无可执行方案",
                                    "全部方案要么可复用、要么预检未通过。")
            return
        confirmed = QMessageBox.question(
            self, "确认提交实验",
            f"{self.job.values()['title']}\n{self.summary.text()}\n"
            "是否继续？")
        if confirmed != QMessageBox.Yes:
            return
        try:
            self._inputs()
        except ValueError as exc:
            QMessageBox.warning(self, "检查输入", str(exc))
            return
        project_id = str(self.project_combo.currentData())
        revision_id = str(self.revision_combo.currentData())
        project = self.context.catalog.get_project(project_id)
        synthetic = bool(project and project["kind"] in ("synthetic", "sandbox"))
        experiment = Experiment(
            id=stable_id("exp", project_id, uuid4().hex), project_id=project_id,
            name=f"experiment-{utc_now()[:19].replace(':', '')}",
            title=f"{self.job.values()['title']} · {len(self._variants)} 方案",
            spec={"revision_id": revision_id, "variants": [v.label for v in self._variants],
                  "job": self.job.values(),
                  "stages": read_schedule(self.schedule), "factors": self._selected_factors()},
        )
        self.context.catalog.upsert_experiment(experiment)
        created: list[str] = []
        failures = []
        for variant, row in zip(self._variants, self._preview.rows):
            if row.duplicate or not row.approved:
                continue
            scenario = Scenario(
                id=stable_id("scn", experiment.id, variant.label),
                experiment_id=experiment.id, name=variant.label, title=variant.label,
                spec=variant.spec,
            )
            self.context.catalog.upsert_scenario(scenario)
            request = request_from_variant(
                project_id, revision_id, variant,
                purpose=f"实验矩阵方案：{variant.label}", kind="candidate")
            request.experiment_id = experiment.id
            request.scenario_id = scenario.id
            result = self.context.compute.submit(request, execute=False)
            if not result.accepted:
                failures.append(result.reason)
                continue
            created.append(result.run_id)
            if synthetic and self.execute_check.isChecked():
                self._run_sandbox(result.run_id, request)
        self.context.changed()
        if failures:
            QMessageBox.warning(self, "未登记的方案", "\n".join(failures))
        self.context.notify(f"实验已提交：新建 {len(created)} 个运行，复用 {len(reusable)} 个结果")
        self.clear()

    def _run_sandbox(self, run_id: str, request) -> None:
        project = self.context.catalog.get_project(request.project_id)
        if not project:
            return
        project_dir = project["store_path"]
        payload = {
            "project_id": request.project_id, "title": request.title,
            "grid": request.grid, "stages": request.stages,
            "scenario_id": request.scenario_id,
        }
        pause_flag = threading.Event()

        def work(progress, cancelled):
            from ..core.sandbox import execute_synthetic_run

            self.context.compute.transition(run_id, "RUNNING")
            return execute_synthetic_run(
                self.context.catalog, run_id, payload, project_dir,
                progress=lambda message, fraction: progress(int(fraction * 100), message),
                pause_requested=pause_flag.is_set, cancelled=cancelled)

        window = self.window()
        tasks = getattr(window, "tasks", None)
        if tasks is not None:
            tasks.run(f"沙盒计算 {request.title or run_id}", work,
                      detail=f"运行 {run_id}")

    def clear(self, *_) -> None:
        self._generation += 1
        self.export_button.setEnabled(False)
        self.preview_table.setRowCount(0)
        self.summary.setText("")
        self.submit_button.setEnabled(False)
        self._preview = None
        self._variants = []
