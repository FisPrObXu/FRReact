"""Experiment Designer: factor matrix, preflight preview, authorised submission."""
from __future__ import annotations

import json
import threading
from uuid import uuid4

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .registered_design import RegisteredDesign
from .responsive import ControlStrip
from .language import english
from .job_settings import JobSettings
from .engine_settings import export_review, plain
from ..core.chemistry import GEMS, summary as chemistry_summary
from .authoring import cell, read_schedule, show_schedule, FactorValues, Numbers, number, text
from ..core.geological_model import is_preparation
from ..core.authoring import mpi_defaults
from ..core.experiments import (
    MAX_VARIANTS, build_variants, factor_catalog, preview, request_from_variant,
)
from ..core.object_model import Experiment, Scenario, stable_id, utc_now


class FactorTable(QTableWidget):
    """Fill unused width until the user sizes the value column explicitly."""
    def __init__(self):
        super().__init__(0, 4)
        self.setHorizontalHeaderLabels(["对比", "参数", "沿用值 / 已勾选的对比值", ""])
        self.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.verticalHeader().hide()
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        for col in (0, 3):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        # The delegate translates at paint time, after Qt measures the raw data.
        labels = [factor.label for factor in factor_catalog().values()]
        fm = self.fontMetrics()
        self.setColumnWidth(1, max(fm.horizontalAdvance(s) for label in labels
                                   for s in (label, english(label))) + 22)
        self._fill_values = True
        self._sizing = False
        header.sectionResized.connect(self._column_resized)

    def _column_resized(self, column, old, new):
        if self._sizing:
            return
        if column == 2:
            self._fill_values = False
        else:
            self._fit_values()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_values()

    def _fit_values(self):
        if not self._fill_values or self._sizing:
            return
        self._sizing = True
        try:
            available = self.viewport().width() - sum(self.columnWidth(i) for i in (0, 1, 3))
            title = self.horizontalHeaderItem(2).text()
            self.setColumnWidth(2, max(available, self.fontMetrics().horizontalAdvance(title) + 22))
        finally:
            self._sizing = False


def stage_condition_readback(spec, stages=None):
    """Per-stage °C/K and MPa/Pa/bar readback with explicit pressure semantics."""
    stages = spec.get("stages") or [] if stages is None else stages
    default_t = spec.get("temperature_C")
    default_p = spec.get("pressure_Pa")
    lines = []
    for i, stage in enumerate(stages, 1):
        t = stage.get("temperature_C", default_t)
        p = stage.get("pressure_Pa", default_p)
        inherited = []
        if stage.get("temperature_C") is None:
            inherited.append("温度继承模型")
        if stage.get("pressure_Pa") is None:
            inherited.append("压力继承模型")
        suffix = ("（" + "、".join(inherited) + "）") if inherited else ""
        if isinstance(t, (int, float)) and isinstance(p, (int, float)):
            lines.append(
                f"阶段 {i} {stage.get('fluid', '')}  {t:g} °C / {t + 273.15:.10g} K · "
                f"{p / 1e6:g} MPa 绝压 / {p / 1e5:.10g} bar / {p:.12g} Pa{suffix}")
        else:
            lines.append(f"阶段 {i} {stage.get('fluid', '')}  温压待填写{suffix}")
    lines.append("压力语义：地层绝压用于边界/阶段；热力学参考压为导出表头 P/T；"
                 "水力驱动压差由边界/达西另算；孔容约束乘子 λ 单位 J/m³，不是压力输入。")
    return "\n".join(lines)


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
        layout.addWidget(title)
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
        layout.addWidget(ControlStrip(self, [header]))

        line = QHBoxLayout()
        self.chemistry_label = plain()
        line.addWidget(self.chemistry_label, 1)
        self.gem_schedule = QComboBox()
        self.gem_schedule.addItem("模型阶段 · 可编辑", "history")
        self.gem_schedule.addItem("四天 · 首段进液与初始水各两天", "short")
        self.gem_schedule.addItem("55R · 四天 Low", "low")
        self.gem_schedule.addItem("55R · 四天 High", "high")
        self.gem_schedule.currentIndexChanged.connect(self._gem_changed)
        line.addWidget(self.gem_schedule)
        self.export_chemistry = QPushButton("导出化学配置…")
        self.export_chemistry.clicked.connect(self._export_chemistry)
        line.addWidget(self.export_chemistry)
        layout.addLayout(line)
        self.registered = RegisteredDesign(self.context)
        layout.addWidget(self.registered, 1)
        from .rm_ht_view import FrozenHistory
        self.hydrothermal=FrozenHistory()
        layout.addWidget(self.hydrothermal,1)
        self.snapshot_button=QPushButton('设置快照…')
        self.snapshot_button.hide()
        self.snapshot_button.clicked.connect(self._snapshots)
        layout.addWidget(self.snapshot_button)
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
        self.gem_period = QComboBox()
        self.gem_period.addItem("耦合步 · 自适应", None)
        self.gem_period.setToolTip("固定间隔用于同供水量对照。保持每日输运子步数，每段须能整除，失败即停。")
        self.gem_period.currentIndexChanged.connect(self._period_changed)
        self.gem_period.hide()
        actions.addWidget(self.gem_period)
        actions.addStretch()
        self.stage_buttons = []
        for title, code in (("添加阶段", "add"), ("移除阶段", "remove"), ("上移", -1), ("下移", 1),
                            ("恢复模型设置", "reset")):
            button = QPushButton(title)
            button.clicked.connect(lambda _, action=code: self._change_schedule(action))
            actions.addWidget(button)
            self.stage_buttons.append(button)
        layout.addWidget(ControlStrip(self.matrix, [actions]))
        self.schedule = QTableWidget(0, 7)
        self.schedule.setHorizontalHeaderLabels(["边界配方", "温度 °C", "历时", "输运步数", "单位", "入口流量 m³/s", "绝压 MPa"])
        self.schedule.horizontalHeader().moveSection(4, 3)
        self.schedule.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for j in (1, 2, 3, 5):
            self.schedule.setItemDelegateForColumn(j, Numbers(self.schedule))
        self.schedule.setMaximumHeight(184)
        layout.addWidget(self.schedule)
        self.gem_condition_readback = QLabel()
        self.gem_condition_readback.setWordWrap(True)
        self.gem_condition_readback.setStyleSheet("color:#4a5568;")
        self.gem_condition_readback.hide()
        layout.addWidget(self.gem_condition_readback)
        self.matrix_splitter = body = QSplitter(Qt.Horizontal)
        body.setChildrenCollapsible(False)
        body.setHandleWidth(7)
        body.setStyleSheet("QSplitter::handle:horizontal { background: palette(mid); "
                           "margin: 0 2px; } QSplitter::handle:hover { background: palette(highlight); }")
        factors_box = QWidget()
        factors_layout = QVBoxLayout(factors_box)
        factors_layout.setContentsMargins(0, 0, 0, 0)
        self.factor_table = FactorTable()
        factors_layout.addWidget(self.factor_table, 1)
        self.gem_dose = QPlainTextEdit()
        self.gem_dose.setReadOnly(True)
        self.gem_dose.setPlaceholderText("生成方案后，在这里核对阶段供液量、水岩比、Mg 和继承条件。")
        factors_layout.addWidget(self.gem_dose,1)
        self.build_button = QPushButton("生成方案并检查")
        self.build_button.setStyleSheet(
            "QPushButton{background:#2b6cb0;color:white;padding:6px;border-radius:4px;}")
        factors_layout.addWidget(self.build_button)
        factors_box.setMinimumWidth(260)
        body.addWidget(factors_box)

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
        self.preview_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.preview_table.setColumnWidth(0, 200)
        self.preview_table.setColumnWidth(7, 210)
        preview_layout.addWidget(self.preview_table, 1)
        buttons = QHBoxLayout()
        self.export_button = QPushButton("保存输入 JSON")
        self.export_button.clicked.connect(self._export_inputs)
        self.export_button.setEnabled(False)
        buttons.addWidget(self.export_button)
        self.submit_button = QPushButton("登记计算请求")
        self.submit_button.setEnabled(False)
        self.open_gem=QPushButton("打开原工单")
        self.open_gem.hide()
        self.open_gem.clicked.connect(lambda: self.context.open_tab("compute",{"run_id":self._existing_gem}))
        self.cancel_button = QPushButton("清空预览")
        self.delete_design = QPushButton("删除实验矩阵…")
        self.delete_design.hide()
        self.delete_design.clicked.connect(self._delete_matrix)
        buttons.addWidget(self.submit_button)
        buttons.addWidget(self.open_gem)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.delete_design)
        buttons.addStretch(1)
        preview_layout.addWidget(ControlStrip(preview_box, [buttons]))
        preview_box.setMinimumWidth(240)
        body.addWidget(preview_box)
        body.setSizes([620, 380])
        layout.addWidget(body, 1)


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
        if not project_id and not self.project_combo.count() and not self.context.project_combo_choices():
            return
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
        self._campaign = self.entry
        self.revision_combo.setEnabled(True)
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
        if index < 0:
            self._reload_revisions()
            index = self.revision_combo.findData(revision_id)
        if index >= 0:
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

    def _export_chemistry(self):
        key = self.revision_combo.currentData()
        if key and self.spec == self.context.project_service.model_spec(key):
            spec = dict(self.spec, stages=read_schedule(self.schedule))
            export_review(self, spec, key)
        else:
            self._revision_changed()
            QMessageBox.information(self, "模型已更新", "请重新核对模型版本和阶段。")

    def _revision_changed(self):
        self.gem_period.setCurrentIndex(0)
        self._saved_matrix = None
        self.delete_design.hide()
        revision_id = self.revision_combo.currentData()
        self.entry = getattr(self,'_campaign',None)
        if self.entry and self.entry['model_revision_id']!=revision_id:
            self.entry = None
        self.spec = self.context.project_service.model_spec(revision_id) if revision_id else {}
        self.matching = [key for key in self.prepared
                         if self.revision_ct[key] == self.revision_ct.get(revision_id)]
        self.mode.blockSignals(True)
        self.mode.setCurrentIndex(0)
        self.mode.blockSignals(False)
        self.mode.setVisible(not self.entry and is_preparation(self.spec))
        self._display_design()
        if self.spec.get('rm_ht'):
            return
        if not self.entry:
            self._load_job()
            if self.spec.get("chemistry_engine")==GEMS:
                self._gem_changed()
            else:
                show_schedule(self.schedule, self.spec, self._stage_changed)
            self._reload_factors()

    def _gem_changed(self, *_):
        self.clear()
        self.gem_period.setCurrentIndex(0)
        self.gem_period.hide()
        if self.spec.get('chemistry_engine')!=GEMS:
            return
        spec = self.spec
        plan = spec.get('gem_ct') or {}
        if plan and self.gem_schedule.currentData()=='history':
            from geochemistry.v250 import gem_numerics
            from geochemistry.v250.gem_redox import BASIS
            if (plan.get('table',{}).get('balance_basis')==BASIS and
                    plan.get('model',{}).get('numerics','strict')=='strict'):
                if self.gem_period.count()==1:
                    from ..core.gem_queue import period_label
                    for seconds in gem_numerics.FIXED_PERIODS_S:
                        self.gem_period.addItem(f"耦合步 · 固定 {period_label(seconds)}",seconds)
                self.gem_period.show()
        supplement = plan.get('model',{}).get('sample')=='55R'
        for i in (2,3):
            self.gem_schedule.model().item(i).setEnabled(supplement)
        if not supplement and self.gem_schedule.currentIndex()>1:
            self.gem_schedule.setCurrentIndex(1)
        self.build_button.setEnabled(bool(plan))
        if plan and self.gem_schedule.currentData()!='history':
            from ..core.gem_queue import fixed_stages
            try:
                spec = dict(spec,stages=fixed_stages(spec,self.gem_schedule.currentData()))
            except (ValueError, KeyError) as exc:
                with QSignalBlocker(self.schedule):
                    self.schedule.setRowCount(0)
                self.gem_condition_readback.hide()
                for button in self.stage_buttons:
                    button.hide()
                self.build_button.setEnabled(False)
                self.summary.setText(f"请核对模型阶段与进液绑定。{exc}")
                return
        self._show_gem_stages(spec)

    def _period_changed(self, *_):
        self.clear()
        fixed=self.gem_period.currentData() is not None
        self.schedule.horizontalHeaderItem(3).setText("输运子步/天" if fixed else "输运步数")

    def _update_gem_condition_readback(self, stages):
        if not hasattr(self, "gem_condition_readback"):
            return
        if self.spec.get("chemistry_engine") != GEMS or not self.spec.get("gem_ct"):
            self.gem_condition_readback.hide()
            return
        self.gem_condition_readback.setText(stage_condition_readback(self.spec, stages))
        self.gem_condition_readback.show()

    def _show_gem_stages(self,spec):
        show_schedule(self.schedule,spec,self._stage_changed)
        plan = spec.get('gem_ct')
        editable = bool(plan and self.gem_schedule.currentData()=='history')
        self.schedule.setEnabled(bool(plan))
        rows=min(3,self.schedule.rowCount())
        self.schedule.setMinimumHeight(min(self.schedule.maximumHeight(),
            self.schedule.horizontalHeader().sizeHint().height()+2*self.schedule.frameWidth()
            +sum(self.schedule.rowHeight(i) for i in range(rows))))
        for button in self.stage_buttons:
            button.setVisible(editable)
        self._update_gem_condition_readback(spec.get('stages') or [])
        if not plan:
            return
        q = plan['initial']['boundary']['inlet_flow_m3_s']
        with QSignalBlocker(self.schedule):
            for i,stage in enumerate(spec['stages']):
                for col in (0,4):
                    self.schedule.cellWidget(i,col).setEnabled(editable)
                if not editable:
                    self.schedule.item(i,2).setFlags(self.schedule.item(i,2).flags() & ~Qt.ItemIsEditable)
                item = self.schedule.item(i,1)
                if not editable:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if editable:
                    from frreact_desktop.core import gem_source_registry as registry
                    caps=plan['model'].get('source_capabilities')
                    if caps is None and plan['table'].get('database')==registry.SUPCRTBL_DATABASE:
                        caps=registry.supcrtbl_capabilities()
                    window=registry.tp_window(caps) if isinstance(caps,dict) else None
                    tip=(f"阶段允许 {window[0]:g}–{window[1]:g} °C、{window[2]/1e6:g}–{window[3]/1e6:g} MPa。"
                         "生成方案时重建并回读各温压点。" if window
                         else "该数据源未登记 CT 编译温压窗口。")
                else:
                    tip="四日方案沿用模型温压。"
                item.setToolTip(tip)
                self.schedule.setItem(i,3,cell(plan['steps'],False))
                self.schedule.setItem(i,5,cell(stage.get('inlet_flow_m3_s',q),editable))
                pressure=stage.get('pressure_Pa',plan['table']['P_Pa'])
                self.schedule.setItem(i,6,cell(pressure/1e6 if pressure is not None else None,editable))
                self.schedule.item(i,6).setToolTip(item.toolTip())

    def _gem_stages(self):
        if self.gem_schedule.currentData()!='history':
            return None
        stages = read_schedule(self.schedule)
        for i,stage in enumerate(stages):
            stage['inlet_flow_m3_s'] = number(text(self.schedule,i,5))
            pressure=number(text(self.schedule,i,6))
            stage['pressure_Pa']=pressure*1.e6 if pressure is not None else None
        return stages

    def _load_job(self, settings=None):
        project = self.context.catalog.get_project(self.project_combo.currentData())
        name = self.project_combo.currentText() + " · " + self.revision_combo.currentText().split(" · ")[0]
        defaults = mpi_defaults(self.context.catalog, self.revision_combo.currentData(), self.spec)
        self.job.load(name, settings or defaults, research=bool(project and project["kind"] == "research"))

    def _snapshots(self):
        from .snapshot_dialog import snapshots
        task=self.snapshot_button.property('task')
        if task:
            snapshots(self,task)

    def _display_design(self):
        self.clear()
        self.snapshot_button.hide()
        self.hydrothermal.hide()
        if self.spec.get('rm_ht'):
            for widget in (self.matrix,self.registered,self.export_chemistry,self.gem_schedule,
                           self.history_button,self.execute_check):
                widget.hide()
            self.heading.setText('PhreeqcRM HT')
            self.chemistry_label.setText(self.spec['name'])
            self.hydrothermal.load(self.context.catalog,self.revision_combo.currentData(),self.spec)
            from ..core.rm_ht_queue import SOLVER
            task=self.context.catalog.scalar('SELECT id FROM runs WHERE solver=? AND model_revision_id=? ORDER BY created DESC LIMIT 1',
                                             (SOLVER,self.revision_combo.currentData()))
            self.snapshot_button.setProperty('task',task)
            self.snapshot_button.setVisible(bool(task))
            return
        draft = is_preparation(self.spec) and self.mode.currentData()=="history"
        history = bool(self.entry or draft)
        try:
            caption = chemistry_summary(self.spec)
        except ValueError as exc:
            caption = str(exc)
        gem = self.spec.get("chemistry_engine") == GEMS
        if not gem:
            self.gem_period.hide()
        self.gem_schedule.setVisible(gem)
        self.factor_table.setVisible(not gem)
        self.gem_dose.setVisible(gem)
        self.job.setVisible(not gem)
        self.schedule.setEnabled(not gem)
        if not gem:
            self.schedule.setMinimumHeight(0)
        # The chemistry banner already identifies the GEMS solver. Keep the
        # specimen and registry status readable on a laptop with both docks.
        self.preview_table.setColumnHidden(2,gem)
        self.preview_table.setColumnHidden(6,gem or bool(self.spec.get('ct_source')))
        for j in (5,6):
            self.schedule.setColumnHidden(j,not gem)
        for button in self.stage_buttons:
            button.setVisible(not gem)
        self.build_button.setEnabled(not gem or bool(self.spec.get("gem_ct")))
        if gem:
            caption += "  ·  " + str(self.spec.get("transport_backend") or "待指定输运")
            plan = self.spec.get("gem_ct")
            if plan:
                boundary = plan['initial']['boundary']
                caption += (f"  ·  {plan['model'].get('ranks','?')} MPI · {boundary.get('inlet','?')} → "
                            f"{boundary.get('outlet','?')} · 换液继承两水域及岩体，按阶段生成温压体系")
            else:
                caption += "  ·  待生成 CT 体系"
        self.chemistry_label.setText(caption if self.spec else "")
        self.export_chemistry.setVisible(bool(self.spec and not history))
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
        # The tab manager reuses this page. Keep its embedded editors alive
        # across refreshes and never dispatch itemChanged on incomplete rows.
        with QSignalBlocker(self.factor_table):
            self._populate_factors()
        self.clear()

    def _populate_factors(self):
        catalog = factor_catalog(self.context.database_manager.list())
        self.factor_options = {}
        stages = read_schedule(self.schedule)
        ct = self.spec.get("ct_source")
        factors = [(key, factor) for key, factor in catalog.items()
                   if not (key == "database" and self.spec.get("chemistry_engine") == GEMS)
                   and not (ct and key in ("rock", "inventory"))]
        self.factor_table.setRowCount(len(factors))
        for row, (key, factor) in enumerate(factors):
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
            check = self._factor_cell(row, 0)
            check.setFlags(check.flags() | Qt.ItemIsUserCheckable)
            check.setCheckState(Qt.Unchecked)
            check.setData(Qt.UserRole, key)
            self._factor_cell(row, 1).setText(factor.label)
            self._put_values(row, values)
            if self.factor_table.cellWidget(row, 3) is None:
                button = QPushButton("设置…")
                button.clicked.connect(lambda _, i=row: self._edit_values(i))
                self.factor_table.setCellWidget(row, 3, button)

    def _factor_cell(self, row, column):
        item = self.factor_table.item(row, column)
        if item is None:
            item = cell("", False)
            self.factor_table.setItem(row, column, item)
        return item

    def _put_values(self, row, values):
        self._factor_cell(row, 2).setData(Qt.UserRole, values)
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
        self._update_gem_condition_readback(stages)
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
        gem = self.spec.get("chemistry_engine")==GEMS
        stages = self._gem_stages() if gem else read_schedule(self.schedule)
        if stages is None:
            return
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
            self.gem_period.setCurrentIndex(0)
            stages = self.spec.get("stages", [])
        else:
            return
        if gem:
            self._show_gem_stages(self.spec | {"stages": stages})
            self._stage_changed()
            self.schedule.setCurrentCell(min(i,len(stages)-1),0)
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
        if self._gem_input:
            from PySide6.QtWidgets import QFileDialog
            from ..core.geo_request import encode
            path,_ = QFileDialog.getSaveFileName(self,"保存原生 CT 工单","gem-ct.json","JSON (*.json)")
            if path:
                try:
                    with open(path,"xb") as f:
                        f.write(encode(self._gem_input))
                except OSError as exc:
                    QMessageBox.warning(self,"保存输入",str(exc))
            return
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

    @staticmethod
    def _dose_preview(doc):
        plan = doc['plan']
        dry = plan['initial']['dry_kg']
        area = plan['model']['area_m2']
        pore = plan['volume']['projected_pore_m3']
        from geochemistry.v250 import gem_design as gd
        mass = gd.water_species(plan['table'])['mass_kg_mol']
        initial = gd.initial_water_key(plan['model'],plan['waters'])
        lines = [f"{plan['model']['specimen']}  ·  {doc['revision']}",
                 f"初始水 {initial}  ·  先独立平衡，再按阶段连续供液",
                 f"投影孔容 {pore*1e9:.5g} μL  ·  初始干岩 {dry*1e6:.5g} mg"]
        fixed=plan.get('coupling_clock')
        if fixed:
            from ..core.gem_queue import period_label
            lines.append(f"固定耦合步 {period_label(fixed['interval_s'])}  ·  每步 {fixed['transport_substeps']} 个输运子步  ·  失败即停")
        else:
            lines.append(f"自适应耦合步  ·  每步 {plan['steps']} 个输运子步")
        for stage in doc['schedule']:
            q = stage.get('inlet_flow_m3_s',plan['initial']['boundary']['inlet_flow_m3_s'])
            selected=plan.get('points',{}).get(stage.get('point'),plan)
            w = selected['waters'][stage['bath']]
            point=selected['table']
            digest=selected['template']['binding']['sha256'] if 'point' in stage else plan['model']['system']
            volume = q*(stage['end_s']-stage['start_s'])
            dose = volume/w['solution_m3']
            magnesium = w['inventory'].get('Mg')
            mg_text = "未配置" if magnesium is None else f"{magnesium*dose:.6g} mol"
            lines.extend(["",f"{stage['bath']}  ·  累计至 {stage['end_s']/86400:g} 天  ·  入口 pH {w['pH']:.3f}",
                          f"{point['T_K']-273.15:g} °C  ·  {point['P_Pa']/1e6:g} MPa  ·  体系 {digest[:16]}",
                          f"Darcy 通量 {q/area:.6g} m/s  ·  供液 {volume:.6g} m³",
                          f"{volume/pore:.6g} PV  ·  水岩比 {dose*w['free_water_mol']*mass/dry:.6g} kg/kg",
                          "Mg 输入 "+mg_text])
            if fixed:
                count=int((stage['end_s']-stage['start_s'])/fixed['interval_s'])
                lines.append(f"{count} 次耦合  ·  共 {count*fixed['transport_substeps']} 个输运子步")
        lines.extend(["","PV 按预平衡前投影孔容。水岩比按进液自由水和初始干岩质量。以上为计划剂量，压力储水交换另计。"])
        return "\n".join(lines)

    def restore_gem(self,run_id):
        if self.spec.get('rm_ht'):
            from ..core.rm_ht_queue import registered
            if registered(self.context.catalog,run_id)['revision']!=self.revision_combo.currentData():
                raise ValueError("未找到原工单的模型修订和项目")
            self._display_design()
            return
        from ..core import gem_queue
        self.clear()
        doc=gem_queue.registered(self.context.catalog,run_id)
        if (self.revision_combo.currentData()!=doc['revision'] or
                self.project_combo.currentData()!=doc['project_id']):
            raise ValueError("未找到原工单的模型修订和项目")
        self.gem_schedule.setCurrentIndex(self.gem_schedule.findData(doc['kind']))
        plan=doc['plan']
        period=plan.get('coupling_clock',{}).get('interval_s')
        idx=self.gem_period.findData(period) if period else 0
        if idx<0:
            raise ValueError("无法识别已登记的固定耦合步")
        self.gem_period.setCurrentIndex(idx)
        stages=[dict(fluid=s['bath'],duration_s=s['end_s']-s['start_s'],
                     temperature_C=s.get('temperature_C',self.spec['temperature_C']),
                     pressure_Pa=s.get('pressure_Pa',self.spec['pressure_Pa']),
                     inlet_flow_m3_s=s.get('inlet_flow_m3_s',plan['initial']['boundary']['inlet_flow_m3_s']),
                     transport_steps=plan['steps']) for s in doc['schedule']]
        self._show_gem_stages(dict(self.spec,stages=stages))
        self.schedule_title.setText('已登记实验 · '+run_id)
        self._display_gem_request(doc,gem_queue.fingerprint(doc))

    def _display_gem_request(self,doc,key):
        from ..core import gem_queue
        existing=gem_queue.existing_run(self.context.catalog,doc)
        self._gem_input = doc
        self._existing_gem=existing
        self.open_gem.setVisible(bool(existing))
        plan = doc['plan']
        self.preview_table.setRowCount(1)
        model = plan['model']
        source = gem_queue.source_spec(plan)
        grid = '×'.join(map(str,reversed(model['shape_zyx'])))
        for i,value in enumerate((model['specimen'],source.get('name') or source['id'],'PETSc · MPI · GEMS3K',grid,
                ' → '.join(s['bath'] for s in doc['schedule']),existing or '独立 A0','—','已登记' if existing else '通过')):
            self.preview_table.setItem(0,i,cell(value,False))
            self.preview_table.item(0,i).setToolTip(str(value))
        base_q = plan['initial']['boundary']['inlet_flow_m3_s']
        rates = ' → '.join(f"{s['bath']} {s.get('inlet_flow_m3_s',base_q):.6g}" for s in doc['schedule'])
        self.summary.setText(f"工单 {key[:16]}   ·   {model['ranks']} MPI   ·   A0 {plan['table']['P_Pa']/1e6:g} MPa   ·   "
            f"{plan['table']['T_K']-273.15:g} °C   ·   {rates} m³/s")
        self.gem_dose.setPlainText(self._dose_preview(doc))
        if existing:
            old=self.context.catalog.get_run(existing)
            if old['identity_hash']!=key:
                self.summary.setText(f"相同计算输入已登记 · {existing} · {old['status']}\n"
                                     f"原项目 {old['project_id']} · 原修订 {old['model_revision_id']}，保留原绑定")
        self.submit_button.setEnabled(not existing)
        self.export_button.setEnabled(True)

    def build_preview(self) -> None:
        if self.spec.get('rm_ht'):
            return
        if self.spec.get("chemistry_engine") == GEMS:
            self.clear()
            if not self.spec.get('gem_ct'):
                return
            from ..core import gem_queue
            try:
                doc = gem_queue.prepare(self.context.catalog,self.revision_combo.currentData(),self.gem_schedule.currentData(),
                                        stages=self._gem_stages(),period_s=self.gem_period.currentData())
                key = gem_queue.fingerprint(doc)
                self._display_gem_request(doc,key)
            except (OSError,RuntimeError,ValueError,TypeError,KeyError) as exc:
                self.summary.setText(str(exc))
            return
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
        if self.spec.get('rm_ht'):
            return
        if self.spec.get("chemistry_engine") == GEMS:
            from ..core import gem_queue
            if not self._gem_input:
                return
            try:
                rid,kind = self.revision_combo.currentData(),self.gem_schedule.currentData()
                run = gem_queue.submit(self.context.catalog,rid,kind,stages=self._gem_stages(),
                                       expected=self._gem_input,period_s=self.gem_period.currentData())
                self.context.changed()
                self.submit_button.setEnabled(False)
                self.summary.setText("已登记 "+run)
                gem_queue.wake()
            except (ValueError,OSError,RuntimeError) as exc:
                QMessageBox.warning(self,"计算调度",str(exc))
            return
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
        self._gem_input = None
        self._existing_gem = ''
        self.open_gem.hide()
        self.gem_dose.clear()
        self._generation += 1
        self.export_button.setEnabled(False)
        self.preview_table.setRowCount(0)
        self.summary.setText("")
        self.submit_button.setEnabled(False)
        self._preview = None
        self._variants = []
