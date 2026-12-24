"""Model Builder: case-independent rock / mineral / fluid / grid / boundary editor."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QUndoCommand, QUndoStack
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
    QScrollArea, QTabWidget, QVBoxLayout, QWidget,
)

from ..core.object_model import utc_now
from ..core.authoring import KINDS, derive, detach, inlet_area, kind, phase_names, recipes, resolve_stages
from .authoring import (Numbers, ParameterCopy, SolutionEditor, cell, combo, numeric,
                        read_schedule, show_schedule, text)
from .geological_model import GeologicalModel
from .engine_settings import EngineSettings
from .modeling_decisions import ModelingDecisionPanel
from ..core.chemistry import PHREEQC, GEMS, review
from ..core.project_service import research_model_spec
from ..core.model_copy import (TEMPLATE_KINDS, apply_template_payload, merge_revision_meta,
                               overwrite_revision, revision_conflict, template_payload)


def material_caption(material):
    """A transferred name can contradict the structural role. Keep the saved input untouched."""
    name = material.get("name", "")
    if (material.get("material_kind") == "fill" and material.get("initial_state") == "reopened"
            and "致密" in name):
        return "重开充填区（完全去充填）"
    return name


class _SpecCommand(QUndoCommand):
    def __init__(self, page: "ModelBuilderPage", before: dict, after: dict, text: str):
        super().__init__(text)
        self.page = page
        self.before = copy.deepcopy(before)
        self.after = copy.deepcopy(after)

    def undo(self) -> None:
        self.page._apply_spec(self.before)

    def redo(self) -> None:
        self.page._apply_spec(self.after)


class ModelBuilderPage(QWidget):
    def __init__(self, context, parent: QWidget | None = None, *,
                 project_id: str = "", revision_id: str = "",
                 read_only: bool = False, blank_draft: bool = False,
                 workspace_root=None):
        super().__init__(parent)
        self.context = context
        self.fixed_project_id = str(project_id or "")
        self.requested_revision_id = str(revision_id or "")
        self.read_only = bool(read_only)
        self.blank_draft = bool(blank_draft)
        self._workspace_root = workspace_root
        self.window_identity = ""
        self.pending_template_source: dict | None = None
        self._loaded_revision_id = ""
        self._loaded_content_hash = ""
        self.spec = research_model_spec()
        self._loading = False
        self.undo_stack = QUndoStack(self)
        self._build()
        if not self.fixed_project_id:
            context.projectChanged.connect(lambda _: self._reload_projects())
        self._reload_projects()
        self.mark_clean()
        if self.read_only:
            self._set_read_only()

    # -------------------------------------------------------------------- UI
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = self.heading = QLabel("模型编辑器")
        title.setStyleSheet("font-size:16px; font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(QLabel("项目"))
        self.project_combo = QComboBox()
        self.project_combo.setMinimumWidth(170)
        header.addWidget(self.project_combo)
        header.addWidget(QLabel("版本"))
        self.revision_combo = QComboBox()
        self.revision_combo.setMinimumWidth(190)
        header.addWidget(self.revision_combo)
        self.diff_button = QPushButton("与上一版本比较")
        self.load_template_button = QPushButton("载入模板")
        self.new_revision_button = QPushButton("保存…")
        self.new_revision_button.setStyleSheet(
            "QPushButton{background:#2f855a;color:white;padding:5px 10px;border-radius:4px;}")
        self.copy_params = QPushButton("复制模型参数…")
        self.copy_params.clicked.connect(self._copy_params)
        self.design_button = QPushButton("实验设计器")
        self.design_button.clicked.connect(self._design)
        header.addWidget(self.design_button)
        header.addWidget(self.new_revision_button)
        self.validate_button = QPushButton("校验模型")
        header.addWidget(self.validate_button)
        layout.addLayout(header)

        self.validation = QLabel("模型尚未校验")
        self.validation.setStyleSheet("color:#4a5568;")
        self.validation.setWordWrap(True)
        layout.addWidget(self.validation)

        self.geological = GeologicalModel()
        self.geological.hide()
        layout.addWidget(self.geological, 1)
        from .rm_ht_view import FrozenHistory
        self.hydrothermal=FrozenHistory()
        layout.addWidget(self.hydrothermal,1)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self._build_materials_tab()
        self._build_minerals_tab()
        self._build_fluids_tab()
        self._build_grid_tab()
        self._build_reservoir_tab()
        self.chemistry = EngineSettings()
        self.tabs.insertTab(0, self.chemistry, "计算体系")
        self.tabs.setCurrentWidget(self.chemistry)
        self.chemistry.changed.connect(self._engine_changed)
        self.chemistry.generate.clicked.connect(self._generate_native)
        self.decisions_panel = ModelingDecisionPanel(workspace_root=self._workspace_root)
        self.decisions_panel.preview_input = self._preview_input
        self.tabs.insertTab(1, self.decisions_panel, "建模决策")
        self.decisions_panel.draftRequested.connect(self._decision_draft)
        self.decisions_panel.engineRequested.connect(self._decision_engine_requested)
        self.tabs.currentChanged.connect(self._review_chemistry)
        self.frozen_settings = QPlainTextEdit()
        self.frozen_settings.setReadOnly(True)
        self.native_tab = self.tabs.addTab(self.frozen_settings, "原生执行设置")

        self.footer = QWidget()
        footer = QHBoxLayout(self.footer)
        footer.setContentsMargins(0,0,0,0)
        self.model_name = QLineEdit()
        self.model_name.setPlaceholderText("模型名称")
        self.model_name.setMinimumWidth(224)
        footer.addWidget(QLabel("模型名称"))
        footer.addWidget(self.model_name)
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("说明 / 科学目的")
        footer.addWidget(self.notes, 1)
        footer.addWidget(self.copy_params)
        footer.addWidget(self.diff_button)
        footer.addWidget(self.load_template_button)
        layout.addWidget(self.footer)

        self.project_combo.currentIndexChanged.connect(self._load_revision_list)
        self.revision_combo.currentIndexChanged.connect(self._load_revision)
        self.diff_button.clicked.connect(self.compare_with_previous)
        self.load_template_button.clicked.connect(self.load_template)
        self.new_revision_button.clicked.connect(self.save_revision)
        self.validate_button.clicked.connect(self.validate)
        self.mineral_table.itemChanged.connect(self._minerals_edited)
        for box in self.tabs.findChildren(QComboBox):
            box.currentIndexChanged.connect(self.validation.hide)
        for edit in self.tabs.findChildren(QLineEdit):
            edit.textEdited.connect(self.validation.hide)
        self.stage_table.itemChanged.connect(self._stages_edited)
        for table, name in ((self.material_table, "材料类别"),
                            (self.mineral_table, "矿物配置"),
                            (self.stage_table, "流体阶段")):
            self._install_table_copy(table, name)
        self._apply_spec(self.spec)

    def _build_materials_tab(self) -> None:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        self.ct_summary = QLabel()
        self.ct_summary.setWordWrap(True)
        layout.addWidget(self.ct_summary)
        self.material_table = QTableWidget(0, 12)
        self.material_table.setHorizontalHeaderLabels([
            "CT 区", "材料名称", "条件初态", "孔隙率", "孔喉体积分数",
            "渗透率 m²", "化学接触", "材料类别", "解释依据", "固相分数和", "反馈指数", "导流",
        ])
        self.material_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.material_table.verticalHeader().setVisible(False)
        header = self.material_table.horizontalHeader()
        header.moveSection(7, 1)
        header.moveSection(header.visualIndex(8), 10)
        header.moveSection(header.visualIndex(11), header.visualIndex(6))
        for j in (1, 4, 5, 8):
            header.setSectionResizeMode(j, QHeaderView.Interactive)
            header.resizeSection(j, {1: 152, 4: 135, 5: 174, 8: 245}[j])
        for j in (3, 4, 5, 10):
            self.material_table.setItemDelegateForColumn(j, Numbers(self.material_table))
        self.material_table.itemChanged.connect(self._refresh_inventory)
        layout.addWidget(self.material_table, 1)
        self.fractions_button = QPushButton("编辑所选分区的矿物组成 →")
        self.fractions_button.clicked.connect(self._show_fractions)
        actions = QHBoxLayout()
        self.aperture_button = QPushButton("按 CT 重算孔喉")
        self.aperture_button.clicked.connect(self._calculate_apertures)
        actions.addWidget(self.aperture_button)
        actions.addWidget(self.fractions_button)
        self.rules_button = QPushButton("分区反应权限…")
        self.rules_button.clicked.connect(self._edit_rules)
        actions.addWidget(self.rules_button)
        from .gem_grid_review import open_review
        self.grid_review_button = QPushButton("网格加密预检…")
        self.grid_review_button.clicked.connect(lambda: open_review(self))
        actions.addWidget(self.grid_review_button)
        layout.addLayout(actions)
        self.tabs.addTab(widget, "CT 与材料类别")

    def _build_minerals_tab(self) -> None:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        self.mineral_table = QTableWidget(0, 6)
        self.mineral_table.setHorizontalHeaderLabels(
            ["矿物相", "角色（原生/次生/惰性/反应）", "初始库存 mol", "有限库存",
             "摩尔体积 m³/mol", "反应权限"])
        self.mineral_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.mineral_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.mineral_table.verticalHeader().setVisible(False)
        for j in (2, 4):
            self.mineral_table.setItemDelegateForColumn(j, Numbers(self.mineral_table))
        self.inventory_summary = QLabel()
        layout.addWidget(self.inventory_summary)
        layout.addWidget(self.mineral_table, 1)
        buttons = QHBoxLayout()
        self.mineral_add_button = QPushButton("添加矿物相")
        self.mineral_remove_button = QPushButton("删除所选")
        self.mineral_add_button.clicked.connect(self._add_mineral)
        self.mineral_remove_button.clicked.connect(self._remove_mineral)
        buttons.addWidget(self.mineral_add_button)
        buttons.addWidget(self.mineral_remove_button)
        choose_phase = QPushButton("选择数据库相…")
        choose_phase.clicked.connect(self._choose_phase)
        buttons.addWidget(choose_phase)
        from .gem_phase_review import open_review
        self.phase_review_button = QPushButton("逐相审查…")
        self.phase_review_button.clicked.connect(lambda: open_review(self))
        buttons.addWidget(self.phase_review_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.tabs.addTab(widget, "岩石与矿物")

    def _build_fluids_tab(self) -> None:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        tools = QHBoxLayout()
        self.recipe_selector = QComboBox()
        tools.addWidget(QLabel("边界配方"))
        tools.addWidget(self.recipe_selector, 1)
        for title, new in (("新增配方", True), ("编辑配方", False)):
            button = QPushButton(title)
            button.clicked.connect(lambda _, create=new: self._edit_solution(create))
            tools.addWidget(button)
        initial = QPushButton("用作初始水")
        initial.clicked.connect(self._use_initial)
        tools.addWidget(initial)
        layout.addLayout(tools)
        self.stage_table = QTableWidget(0, 7)
        self.stage_table.setHorizontalHeaderLabels(
            ["边界配方", "规定温度 °C", "历时", "输运步数", "历时单位", "绝压 MPa", "入口流量 m³/s"])
        self.stage_table.horizontalHeaderItem(1).setToolTip(
            "进液与反应区共用本段规定温度，不求解能量方程。初始水在初始条件页单独设置。")
        self.stage_table.horizontalHeader().moveSection(4, 3)
        self.stage_table.horizontalHeader().moveSection(5, 2)
        self.stage_table.horizontalHeaderItem(5).setToolTip(
            "阶段反应参考绝压，留空继承初始绝压。入口驱动压差在边界页设置。")
        self.stage_table.horizontalHeaderItem(6).setToolTip(
            "地史阶段流量，留空继承边界页流量。四日方法对照按工单流量供液。")
        for j in (1, 2, 3, 5, 6):
            self.stage_table.setItemDelegateForColumn(j, Numbers(self.stage_table))
        self.stage_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.stage_table.verticalHeader().setVisible(False)
        layout.addWidget(self.stage_table, 1)
        buttons = QHBoxLayout()
        self.stage_add_button = QPushButton("添加阶段")
        self.stage_remove_button = QPushButton("删除所选")
        self.stage_add_button.clicked.connect(self._add_stage)
        self.stage_remove_button.clicked.connect(self._remove_stage)
        buttons.addWidget(self.stage_add_button)
        buttons.addWidget(self.stage_remove_button)
        for title, delta in (("上移", -1), ("下移", 1)):
            button = QPushButton(title)
            button.clicked.connect(lambda _, offset=delta: self._move_stage(offset))
            buttons.addWidget(button)
        buttons.addStretch(1)
        self.stage_build_button = QPushButton("生成缺少的温压点")
        self.stage_build_button.clicked.connect(self._build_stage_points)
        buttons.addWidget(self.stage_build_button)
        layout.addLayout(buttons)
        self.stage_hint = QLabel()
        self.stage_hint.setWordWrap(True)
        layout.addWidget(self.stage_hint)
        self.tabs.addTab(widget, "流体与温度历史")

    def _build_grid_tab(self) -> None:
        widget = QWidget()
        form = QFormLayout(widget)
        self.nx = QSpinBox(); self.ny = QSpinBox(); self.nz = QSpinBox()
        for box in (self.nx, self.ny, self.nz):
            box.setRange(0, 512)
            box.setSpecialValueText("待填写")
        faces = ["", "x-", "x+", "y-", "y+", "z-", "z+"]
        self.inlet = combo(faces)
        self.outlet = combo(faces)
        self.boundary_mode = QComboBox()
        self.boundary_mode.addItem("待选择", "")
        self.boundary_mode.addItem("定流量", "discharge")
        self.boundary_mode.addItem("定压差", "pressure")
        self.boundary_mode.addItem("定 Darcy 通量", "darcy")
        self.flux = numeric(QLineEdit())
        self.area = QLabel()
        self.inlet.currentTextChanged.connect(self._show_flux)
        self.boundary_mode.currentIndexChanged.connect(self._show_flux)
        self.flux.textChanged.connect(self._show_flux)
        self.inlet_flow = QLineEdit()
        self.pressure_drop = QLineEdit()
        form.addRow("X 网格数", self.nx)
        form.addRow("Y 网格数", self.ny)
        form.addRow("Z 网格数", self.nz)
        form.addRow("入口边界", self.inlet)
        form.addRow("出口边界", self.outlet)
        form.addRow("驱动模式", self.boundary_mode)
        form.addRow("入口外表面积", self.area)
        form.addRow("Darcy 通量 m/s", self.flux)
        form.addRow("入口流量 m³/s", self.inlet_flow)
        form.addRow("入口到出口压差 Pa", self.pressure_drop)
        self.tabs.addTab(widget, "网格与边界")

    def _build_reservoir_tab(self) -> None:
        widget = QWidget()
        form = QFormLayout(widget)
        self.porosity = QLineEdit()
        self.permeability = QLineEdit()
        self.permeability.setPlaceholderText("分区设置见 CT 与材料类别")
        self.fluid_name = QLineEdit()
        self.composition = QPushButton("编辑初始水")
        self.composition.clicked.connect(lambda: self._edit_solution(False, initial=True))
        self.fluid_name.setReadOnly(True)
        self.temperature = QLineEdit()
        self.pressure = QLineEdit()
        self.feedback = QComboBox()
        for title, code in (("动态更新", "dynamic"), ("固定流量", "fixed-discharge"), ("关闭", "off")):
            self.feedback.addItem(title, code)
        self.pore_volume = QLineEdit()
        self.rock_name = QLineEdit("通用原岩")
        self.gas_enabled = QCheckBox("启用气相")
        self.gas_enabled.toggled.connect(lambda yes: self.gas_co2_pa.setEnabled(yes))
        self.gas_co2_pa = QDoubleSpinBox()
        self.gas_co2_pa.setRange(0.0, 1e9)
        self.gas_co2_pa.setDecimals(0)
        self.gas_co2_pa.setValue(1.0e5)
        self.kinetics_mode = QComboBox()
        self.kinetics_mode.addItem("局部平衡", "local-equilibrium")
        self.kinetics_mode.addItem("动力学", "kinetic")
        self.kinetics_mode.currentIndexChanged.connect(lambda i: self.rate_law.setEnabled(i == 1))
        self.rate_law = QLineEdit("none")
        self.database_combo = QComboBox()
        self.database_combo.setMinimumWidth(220)
        form.addRow("原岩组合", self.rock_name)
        form.addRow("孔隙率", self.porosity)
        form.addRow("渗透率 m²", self.permeability)
        form.addRow("孔容 m³", self.pore_volume)
        form.addRow("初始流体", self.fluid_name)
        self.composition_label = QLabel("流体组成")
        form.addRow(self.composition_label, self.composition)
        form.addRow("初始温度 °C", self.temperature)
        form.addRow("压力 Pa", self.pressure)
        form.addRow("水力反馈", self.feedback)
        form.addRow(self.gas_enabled, self.gas_co2_pa)
        form.addRow("动力学模式", self.kinetics_mode)
        form.addRow("速率律", self.rate_law)
        form.addRow("热力学数据库", self.database_combo)
        viewport = QScrollArea()
        viewport.setWidgetResizable(True)
        viewport.setFrameShape(QScrollArea.NoFrame)
        viewport.setWidget(widget)
        self.tabs.addTab(viewport, "储层、热力学与反馈")
        for editor in (self.inlet_flow, self.pressure_drop, self.temperature, self.pressure,
                       self.porosity, self.pore_volume, self.permeability):
            numeric(editor)
        self._reload_databases()

    def _generate_native(self):
        from .engine_settings import NativeDesign
        from .gem_source_picker import GemSourcePicker
        from ..core.brothers import from_ct, regenerate
        from ..core.gem_preflight import verified_ct_source
        from ..core.gem_source_registry import capability, supports
        try:
            plan = self.spec.get('gem_ct')
            from ..core.authoring import ct_grid_issue
            grid = dict(self.spec.get("grid") or {})
            for key in ("nx", "ny", "nz"):
                widget = getattr(self, key, None)
                if widget is not None:
                    grid[key] = widget.value()
            issue = ct_grid_issue((self.spec.get("ct_source") or {}).get("native_shape_zyx"), grid)
            picker = GemSourcePicker(self, plan=plan, recipes=self.solutions if plan else None,
                                     ct_issue=issue)
            if picker.exec() != QDialog.Accepted:
                return
            selected = picker.source_ref
            if (not isinstance(selected, dict) or not selected.get('path')
                    or not selected.get('sha256')
                    or not picker.source_template_sha256
                    or picker.source.currentData() == 'gems:mines'):
                raise ValueError("请选择已核验且可生成的数据源")
            before = self._collect_spec()
            fresh = not before.get('gem_ct')
            draft = (from_ct(before, self.context.catalog, self.project_combo.currentData(),
                             draft_only=True, source=dict(selected)) if fresh else before)
            resolved = verified_ct_source(draft['gem_ct'])
            bound = draft['gem_ct'].get('inputs', {}).get('source') or {}
            if (bound.get('sha256') != picker.source_template_sha256
                    or Path(selected['path']).resolve() != Path(
                        resolved['path'] if isinstance(resolved, dict) else resolved).resolve()):
                raise ValueError("当前模型的标准态模板与所选数据库不符。请从 CT 新建修订并重新绑定化学项。")
            if isinstance(resolved, dict):
                for key in ('source_id', 'source_name', 'branch', 'fingerprint'):
                    if selected.get(key) != resolved.get(key):
                        raise ValueError("所选数据源的来源分支或原生指纹与当前模型不符")
                if selected.get('capabilities') != resolved.get('capabilities'):
                    raise ValueError("所选数据源的能力登记与当前模型不一致")
                if not supports(resolved['capabilities'], 'ct_projection') or \
                        capability(resolved['capabilities'], 'ct_projection').get('compiler') != 'standard_state+gem_design':
                    raise ValueError("所选数据源未登记 CT 投影编译能力")
            dialog = NativeDesign(draft, fresh, self)
            if dialog.exec() != QDialog.Accepted:
                return
            verified_ct_source(draft['gem_ct'])
            if getattr(dialog, 'redox', None) is not None and dialog.redox.isChecked():
                from ..core import brothers
                from geochemistry.v250.gem_system import fingerprint
                selected_draft = dialog.generation_spec()
                directory = brothers.ROOT/'systems'/fingerprint(['finite-redox',selected_draft])
                draft = brothers.finite_redox_draft(selected_draft, directory)
                dialog = NativeDesign(draft, False, self)
                if dialog.exec() != QDialog.Accepted:
                    return
            after = regenerate(dialog.generation_spec(), *dialog.choices(), dialog.activity.currentData(),
                               self.chemistry.mode.currentData(), numerics=dialog.numerics.currentData())
            self.undo_stack.push(_SpecCommand(self, before, after, "生成 GEMS3K 体系"))
            self.validate()
        except (ValueError, TypeError, RuntimeError, KeyError, OSError, IndexError) as exc:
            QMessageBox.warning(self, "无法生成体系", str(exc))

    def _engine_changed(self):
        editable = not self.read_only and not self.spec.get("frozen_native")
        for widget in (self.chemistry.selector, self.chemistry.transport, self.chemistry.pick,
                       self.chemistry.mode, self.chemistry.generate):
            widget.setEnabled(bool(editable))
        self.chemistry.source.setReadOnly(not editable)
        if not editable:
            self.chemistry.mapping.setEnabled(False)
        legacy = self.chemistry.selector.currentText() == PHREEQC
        self.phase_review_button.setVisible(not legacy)
        self.grid_review_button.setVisible(not legacy and bool(self.spec.get("ct_source")))
        self.stage_table.setColumnHidden(5, legacy)
        finite = not legacy and bool((self.spec.get("gem_ct") or {}).get("table", {}).get("balance_basis"))
        self.stage_table.setColumnHidden(6, not finite)
        self.stage_hint.setVisible(finite)
        self.stage_build_button.setVisible(finite)
        if finite and not self._loading:
            self._show_stage_status(self._collect_spec())
        self.gas_enabled.setEnabled(bool(editable and legacy))
        self.gas_enabled.setText("启用气相" if legacy else "独立气相由 DCH 指定")
        self.gas_co2_pa.setEnabled(bool(editable and legacy and self.gas_enabled.isChecked()))
        self.database_combo.setEnabled(bool(editable and legacy))
        self.database_combo.setToolTip("" if legacy else "请在化学引擎页选择独立体系")
        self.validation.hide()
        self._review_chemistry()

    def _review_chemistry(self, *_):
        if (not self._loading and self.tabs.currentWidget() is self.chemistry
                and self.chemistry.selector.currentText() == GEMS):
            draft = self._collect_spec()
            self.chemistry.binding = draft["gem_system"]
            self.chemistry.show_system(draft)

    def _reload_databases(self) -> None:
        current = self.database_combo.currentData()
        self.database_combo.clear()
        self.database_combo.addItem("（未选择）", "")
        from ..core.databases import requires_ht_adapter
        for row in self.context.catalog.list_databases():
            if requires_ht_adapter(row["id"]):
                continue
            self.database_combo.addItem(f"{row['title'] or row['name']}", row["id"])
        if current:
            index = self.database_combo.findData(current)
            if index >= 0:
                self.database_combo.setCurrentIndex(index)

    # ------------------------------------------------------------------- data
    def _reload_projects(self) -> None:
        current = (self.fixed_project_id or self.context.current_project_id
                   or self.project_combo.currentData())
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        for row in self.context.catalog.list_projects():
            self.project_combo.addItem(row["title"] or row["name"], row["id"])
        if current:
            index = self.project_combo.findData(current)
            if index >= 0:
                self.project_combo.setCurrentIndex(index)
        self.project_combo.blockSignals(False)
        self._load_revision_list()
        if self.fixed_project_id:
            self.project_combo.setEnabled(False)

    def _load_revision_list(self) -> None:
        project_id = self.project_combo.currentData()
        self.revision_combo.blockSignals(True)
        self.revision_combo.clear()
        self.revision_combo.addItem("新建模型", "")
        for revision in self.context.project_service.list_revisions(str(project_id or "")):
            roi = (revision["spec"].get("ct_source") or {}).get("roi_id")
            suffix = f" · {roi}" if roi else ""
            self.revision_combo.addItem(
                f"{revision['name']}{suffix} · {revision['title']}", revision["id"])
        if self.blank_draft:
            self.blank_draft = False
            self.revision_combo.setCurrentIndex(0)
        elif self.requested_revision_id:
            index = self.revision_combo.findData(self.requested_revision_id)
            if index >= 0:
                self.revision_combo.setCurrentIndex(index)
            self.requested_revision_id = ""
        elif self.revision_combo.count() > 1:
            self.revision_combo.setCurrentIndex(1)
        self.revision_combo.blockSignals(False)
        self._load_revision()

    def _load_revision(self) -> None:
        self.hydrothermal.hide()
        revision_id = self.revision_combo.currentData()
        self._geo_run = None
        self.geological.reset()
        self.geological.hide()
        self.tabs.show()
        self.footer.show()
        self.heading.setText("模型编辑器")
        self.design_button.hide()
        self.copy_params.setVisible(not self.read_only)
        self.undo_stack.clear()
        self.validation.clear()
        self.validation.hide()
        for button in (self.new_revision_button,self.load_template_button,self.validate_button,self.diff_button):
            button.show()
        if not revision_id:
            self._loaded_revision_id = self._loaded_content_hash = ""
            self._apply_spec(research_model_spec())
            self.mark_clean()
            return
        spec = self.context.project_service.model_spec(str(revision_id))
        row = self.context.catalog.query(
            "SELECT content_hash, model_id FROM model_revisions WHERE id=?", (revision_id,))
        self._loaded_revision_id = str(revision_id)
        self._loaded_content_hash = str(row[0]["content_hash"] or "") if row else ""
        self.pending_template_source = None
        rows = self.context.catalog.query(
            "SELECT * FROM runs WHERE model_revision_id=? AND json_extract(meta_json,'$.campaign_role')='geohistory'",
            (revision_id,))
        self.design_button.show()
        if spec and spec.get("rm_ht"):
            self.spec=spec
            self._geo_run={'model_revision_id':revision_id}
            self.heading.setText("PhreeqcRM HT")
            for widget in (self.tabs,self.footer,self.copy_params,self.new_revision_button,
                           self.load_template_button,self.validate_button,self.diff_button):
                widget.hide()
            self.hydrothermal.load(self.context.catalog,revision_id,spec)
            return
        if rows:
            self.copy_params.hide()
            self._geo_run = rows[0]
            self.spec = spec
            self.heading.setText("模型编辑器 · 地史应用")
            self.tabs.hide()
            self.footer.hide()
            self.geological.show()
            self.undo_stack.clear()
            for button in (self.new_revision_button,self.load_template_button,self.validate_button,self.diff_button):
                button.hide()
            self._read_geology()
            return
        from ..core.authoring import bind_legacy_ct
        spec=bind_legacy_ct(self.context.catalog,revision_id,spec or research_model_spec())
        if (not self.read_only and spec.get("ct_source") and "chemistry_engine" not in spec
                and not any(spec.get(k) for k in ("materials","database_id","minerals","stages","frozen_native"))
                and not (spec.get("fluid") or {}).get("composition")):
            self.tabs.setCurrentWidget(self.chemistry)
            spec=dict(spec,chemistry_engine=PHREEQC,transport_backend="PETSc")
        self._apply_spec(spec)
        self._show_native_study(str(revision_id))
        self.mark_clean()

    def _read_geology(self):
        self.geological.reset()
        self.validation.hide()
        try:
            db = self.context.database_manager.get(self._geo_run["database_id"])
            self.geological.load(self.spec, self._geo_run, db["title"] if db else self._geo_run["database_id"])
        except (ValueError, KeyError, TypeError, OSError, IndexError) as error:
            self.geological.reset()
            self.validation.setText(f"地史模型读取失败 · {error}")
            self.validation.show()
            return False
        return True

    def _show_native_study(self, revision_id: str) -> None:
        rows = self.context.catalog.query(
            "SELECT name, status, accepted_s, params_json FROM runs "
            "WHERE model_revision_id=? AND json_extract(meta_json,'$.all_phase_study')=1 ORDER BY name",
            (revision_id,),
        )
        if not rows:
            return
        sample = json.loads(rows[0]["params_json"])
        initialization = sample["a0"]
        lines = [f"共同 A0 · {initialization['state']}"]
        if initialization.get("checkpoint"):
            lines.append(f"原生检查点 {initialization['checkpoint']} · 研究历时 0 年")
        for row in rows:
            params = json.loads(row["params_json"])
            plan = params["physical_plan"]
            feeds = " → ".join(stage["fluid"] for stage in plan["stages"])
            lines.append(f"{row['name']} · {feeds} · {plan['Q_m3_s']:.10g} m³/s · "
                         f"{row['status']} · 已接受 {float(row['accepted_s'] or 0.)/31557600:.8g} 年")
        phases = sample.get("native_phases", {})
        if phases:
            lines.append("\n矿相 · 数据库别名 · 双向位置 · 位置/容量受限")
            for name, phase in phases.items():
                lines.append(f"{name} · {phase['database_alias']} · {phase['reversible']} · "
                             f"{phase['spatial_or_capacity_limited']}")
        self.frozen_settings.setPlainText("\n".join(lines))
        self.tabs.setTabVisible(self.native_tab, True)

    def _apply_spec(self, spec: dict) -> None:
        self._loading = True
        self._saved_solids = {}
        self.spec = copy.deepcopy(spec)
        title = str(spec.get("name", ""))
        if spec.get("ct_source") and not spec.get("materials") and title.endswith(" · 结构基线"):
            title = self.project_combo.currentText() + " · 结构基线"
        self.model_name.setText(title)
        self.notes.setText(str(spec.get("notes", "")))
        ct = spec.get("ct_source") or {}
        counts = ct.get("class_voxel_counts", {})
        self.ct_summary.setText(
            f"ROI {ct.get('roi_id', '—')} · 原生 ZYX {ct.get('native_shape_zyx', '—')}"
            if ct else "")
        self.ct_summary.setToolTip(
            f"样品 {ct.get('sample_id','—')}\n数据集 {ct.get('field_set_id','—')}\n"
            f"结构包 SHA-256 {ct.get('archive_sha256','—')}" if ct else "")
        saved = {str(row["label"]):row for row in spec.get("materials", [])}
        self.material_table.setRowCount(0)
        for label in sorted(set(counts)|set(saved), key=int):
            index = self.material_table.rowCount()
            self.material_table.insertRow(index)
            material = saved.get(label, {})
            code = QTableWidgetItem(label)
            code.setFlags(code.flags() & ~Qt.ItemIsEditable)
            code.setToolTip(f"ROI 内 {counts.get(label, 0):,} 个体素")
            self.material_table.setItem(index,0,code)
            initial = QComboBox()
            for name,value in (("待选择",""),("保留原状","retained"),("部分去充填","partial_removal"),
                               ("完全去充填","reopened"),("观测孔隙","observed_void")):
                initial.addItem(name,value)
            initial.setCurrentIndex(max(0,initial.findData(material.get("initial_state",""))))
            self.material_table.setCellWidget(index,2,initial)
            role = QComboBox()
            for value, title in KINDS.items():
                role.addItem(title, value)
            role.setCurrentIndex(max(0, role.findData(kind(material))))
            self.material_table.setCellWidget(index, 7, role)
            access = combo(["", "可达", "不可达"], material.get("hydraulic_domain") or "")
            access.setToolTip("可达性控制该区能否接触水。渗透率控制过水能力。")
            self.material_table.setCellWidget(index, 6, access)
            flow = combo(["开启", "关闭"], "开启" if material.get("flow_enabled", True) else "关闭")
            flow.setToolTip("关闭时原生导流渗透率为零，保留赋值和孔容")
            self.material_table.setCellWidget(index, 11, flow)
            flow.currentIndexChanged.connect(self._refresh_inventory)
            for j, key in ((1, "name"), (3, "porosity"), (4, "throat_fraction"),
                           (5, "permeability_m2"), (8, "interpretation"), (10, "permeability_exponent")):
                self.material_table.setItem(index, j, cell(material.get(key)))
            caption = material_caption(material)
            if caption != material.get("name", ""):
                name = self.material_table.item(index, 1)
                name.setData(Qt.UserRole, (caption, material["name"]))
                name.setText(caption)
                name.setToolTip("按材料角色与初始状态显示，原始名称为 " + material["name"])
            self.material_table.setItem(index, 9, cell("", False))
            access.currentIndexChanged.connect(self._refresh_inventory)
            role.currentIndexChanged.connect(lambda _, i=index: self._kind_changed(i))
            initial.currentIndexChanged.connect(lambda _, i=index: self._state_changed(i))
        labels = self._labels()
        self.permeability.setVisible(not labels)
        self.permeability.parentWidget().layout().labelForField(self.permeability).setVisible(not labels)
        self.fractions_button.setVisible(bool(labels))
        self.rules_button.setVisible(bool(labels) and self._ct())
        self.aperture_button.setVisible(bool(labels) and self._ct())
        self.mineral_table.setRowCount(0)
        headers = ["矿相", "角色", "全样库存 mol" if self._ct() else "库存 mol", "有限",
                   "摩尔体积 m³/mol", "反应权限", "数据库相", "沉淀限域"]
        self.mineral_table.setColumnCount(8 + len(labels))
        self.mineral_table.setHorizontalHeaderLabels(headers + [f"区 {label} · 固相分数" for label in labels])
        mh = self.mineral_table.horizontalHeader()
        for j, width in enumerate([145, 102, 143, 48, 130, 90, 143, 98] + [113] * len(labels)):
            mh.setSectionResizeMode(j, QHeaderView.Interactive)
            mh.resizeSection(j, width)
            if j >= 8:
                self.mineral_table.setItemDelegateForColumn(j, Numbers(self.mineral_table))
        for j in range(self.mineral_table.columnCount()):
            mh.moveSection(mh.visualIndex(j), j)
        for j in range(len(labels)):
            mh.moveSection(mh.visualIndex(j + 8), j + 1)
        self.mineral_table.setColumnHidden(7, not labels)
        self.mineral_table.setColumnHidden(1, bool(labels))
        self.mineral_table.horizontalHeaderItem(7).setToolTip("选择本相唯一允许沉淀的材料区，或保持不限区")
        for mineral in spec.get("minerals", []):
            index = self.mineral_table.rowCount()
            self.mineral_table.insertRow(index)
            name = mineral.get("name", "")
            self.mineral_table.setItem(index, 0, cell(name, not labels))
            self.mineral_table.setItem(index, 6, cell(mineral.get("database_phase") or name))
            zone = QComboBox()
            zone.addItem("按分区权限", "")
            for j, label in enumerate(labels):
                m = saved.get(label, {})
                zone.addItem("区 " + label, label)
                if name in m.get("restricted_precipitation_phases", []):
                    zone.setCurrentIndex(j + 1)
                self.mineral_table.setItem(index, 8 + j, cell(
                    m.get("solid_mineral_fractions", {}).get(name, 0)))
            self.mineral_table.setCellWidget(index, 7, zone)
            self.mineral_table.setItem(index, 1, QTableWidgetItem(str(mineral.get("role", ""))))
            inventory = mineral.get("inventory_mol")
            self.mineral_table.setItem(index, 2, QTableWidgetItem("" if inventory is None else str(inventory)))
            finite = QTableWidgetItem("是" if mineral.get("finite", True) else "否")
            finite.setFlags((finite.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
            if self._ct() or self.read_only or spec.get("frozen_native"):
                finite.setFlags(finite.flags() & ~Qt.ItemIsUserCheckable)
            finite.setCheckState(Qt.Checked if mineral.get("finite", True) else Qt.Unchecked)
            self.mineral_table.setItem(index, 3, finite)
            molar_volume = mineral.get("molar_volume_m3_mol")
            self.mineral_table.setItem(index, 4, QTableWidgetItem("" if molar_volume is None else str(molar_volume)))
            permission = QComboBox()
            for label, code in (("待选择",""),("保留库存","fixed"),("平衡","equilibrium"),
                               ("只溶解","dissolve_only"),("只沉淀","precipitate_only")):
                permission.addItem(label,code)
            permission.setCurrentIndex(max(0,permission.findData(mineral.get("permission",""))))
            permission.currentIndexChanged.connect(self.validation.hide)
            permission.currentIndexChanged.connect(self.decisions_panel.clear_preview)
            zone.currentIndexChanged.connect(self.validation.hide)
            zone.currentIndexChanged.connect(self.decisions_panel.clear_preview)
            self.mineral_table.setCellWidget(index,5,permission)
        try:
            self.solutions = recipes(spec)
        except (OSError, ValueError, KeyError) as exc:
            self.solutions = {}
            self._solution_error = str(exc)
        else:
            self._solution_error = ""
        self.recipe_selector.clear()
        self.recipe_selector.addItems(list(self.solutions))
        show_schedule(self.stage_table, spec | {"solutions": self.solutions}, self._stages_edited)
        for i, stage in enumerate(spec.get("stages", [])):
            pressure = stage.get("pressure_Pa")
            item = cell(pressure / 1e6 if type(pressure) in (float, int) else None)
            item.setToolTip(self.stage_table.horizontalHeaderItem(5).toolTip())
            self.stage_table.setItem(i, 5, item)
            flow = cell(stage.get("inlet_flow_m3_s"))
            flow.setToolTip(self.stage_table.horizontalHeaderItem(6).toolTip())
            self.stage_table.setItem(i, 6, flow)
        grid = spec.get("grid") or {}
        self.nx.setValue(int(grid.get("nx") or 0))
        self.ny.setValue(int(grid.get("ny") or 0))
        self.nz.setValue(int(grid.get("nz") or 0))
        boundary = spec.get("boundary") or {}
        self.inlet.setCurrentText(str(boundary.get("inlet", "")))
        self.outlet.setCurrentText(str(boundary.get("outlet", "")))
        flux = boundary.get("darcy_m_s")
        self.flux.setText(str(flux) if flux is not None else "")
        index = self.boundary_mode.findData("darcy" if flux is not None else str(boundary.get("mode", "")))
        self.boundary_mode.setCurrentIndex(max(0, index))
        for widget, value in (
                (self.inlet_flow, boundary.get("inlet_flow_m3_s")),
                (self.pressure_drop, boundary.get("pressure_drop_Pa")),
                (self.porosity, spec.get("porosity")),
                (self.permeability, spec.get("permeability_m2")),
                (self.pore_volume, spec.get("pore_volume_m3")),
                (self.temperature, spec.get("temperature_C")),
                (self.pressure, spec.get("pressure_Pa"))):
            widget.setText("" if value is None else str(value))
            widget.setPlaceholderText("待填写")
        self.rock_name.setText(str((spec.get("rock") or {}).get("name") or ""))
        gas = spec.get("gas") or {}
        self.gas_enabled.setChecked(bool(gas.get("enabled", False)))
        self.gas_co2_pa.setValue(float(
            (gas.get("partial_pressure_Pa") or {}).get("CO2", 1.0e5)))
        kinetics = spec.get("kinetics") or {}
        index = self.kinetics_mode.findData(str(kinetics.get("mode", "local-equilibrium")))
        self.kinetics_mode.setCurrentIndex(max(0, index))
        self.rate_law.setText(str(kinetics.get("rate_law", "none")))
        fluid = spec.get("fluid") or {}
        self.fluid_name.setText(str(fluid.get("name", "")))
        self.initial_water = copy.deepcopy(fluid)
        self.composition.setText(f"编辑初始水 · {len(fluid.get('composition') or {})} 组分 · "
                                 f"{fluid.get('unit', 'mol/kgw')}")
        index = self.feedback.findData(str(spec.get("hydraulic_feedback", "dynamic")))
        self.feedback.setCurrentIndex(max(0, index))
        index = self.database_combo.findData(spec.get("database_id") or "")
        self.database_combo.setCurrentIndex(max(0, index))
        self.chemistry.load(spec)
        frozen = spec.get("frozen_native")
        self.tabs.setTabVisible(self.native_tab, bool(frozen))
        if frozen:
            summary = ["六条历史的冻结计划", "", "阶段标签页当前对应 " + frozen["stage_table_branch"]]
            for name, branch in frozen["branches"].items():
                plan = branch["settings"]
                rate = plan["independent_flow_case"]["target_inlet_m3_s"]
                elapsed = branch["accepted_years"]
                elapsed_text = f" · 已接受 {elapsed:.6g} 年" if elapsed is not None else ""
                order = " → ".join(step["fluid"] for step in plan["schedule"])
                summary.append(f"{name}  {order}  ·  {rate:.5g} m³/s  ·  {branch['state']}{elapsed_text}")
            summary.append("\n以下为原生冻结参数与配方的读回记录。\n")
            self.frozen_settings.setPlainText("\n".join(summary)
                                              + json.dumps(frozen, ensure_ascii=False, indent=2))
        else:
            self.frozen_settings.clear()
        self.validation.clear()
        self.validation.hide()
        self.validation.setStyleSheet("color:#4a5568;")
        self.new_revision_button.setText("另存为新版本" if self._ct() else "保存…")
        self.new_revision_button.setEnabled(not frozen and not self.read_only)
        self.load_template_button.setEnabled(not frozen)
        # A frozen native model must still be checkable: validation then verifies
        # the frozen native package/hash instead of the editable database inputs.
        self.validate_button.setEnabled(True)
        self.validate_button.setToolTip(
            "校验冻结原生包与哈希" if frozen else "校验模型配置")
        edit = (QAbstractItemView.NoEditTriggers if frozen else
                QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed |
                QAbstractItemView.AnyKeyPressed)
        for table in (self.material_table, self.mineral_table, self.stage_table):
            table.setEditTriggers(edit)
        for editor in self.tabs.findChildren(QLineEdit) + [self.model_name, self.notes]:
            editor.setReadOnly(bool(frozen))
        for widget_type in (QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox, QPushButton):
            for editor in self.tabs.findChildren(widget_type):
                editor.setEnabled(not frozen)
        self.copy_params.setEnabled(not frozen and not self.read_only)
        for editor in (self.porosity, self.pore_volume):
            editor.setReadOnly(bool(frozen or self._ct()))
        self.fluid_name.setReadOnly(True)
        self._loading = False
        self.rate_law.setEnabled(self.kinetics_mode.currentData() == "kinetic")
        self.gas_co2_pa.setEnabled(self.gas_enabled.isChecked())
        self._show_flux()
        self._refresh_inventory()
        self._engine_changed()
        if self.read_only or frozen:
            for widget_type in (QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox, QPushButton):
                for editor in self.tabs.findChildren(widget_type):
                    editor.setEnabled(False)
            for editor in self.tabs.findChildren(QLineEdit):
                editor.setReadOnly(True)
        try:
            self.decisions_panel.load_spec(
                self.spec, revision_id=self._loaded_revision_id,
                title=self.model_name.text().strip() or str(spec.get("name", "")),
                notes=self.notes.text().strip(),
                read_only=bool(self.read_only or frozen))
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            self.validation.setText(f"建模决策面板载入失败：{exc}")
            self.validation.show()
        if self._solution_error:
            self.validation.setText(self._solution_error)
            self.validation.show()

    def _decision_draft(self, draft, text: str = "") -> None:
        if self.read_only or self.spec.get("frozen_native") or self._loading:
            return
        if not isinstance(draft, dict):
            return
        before = self._collect_spec()
        if before == draft:
            self.spec = copy.deepcopy(draft)
            return
        self.undo_stack.push(_SpecCommand(self, before, draft, text or "建模决策"))
        self.validation.hide()

    def _decision_engine_requested(self, engine: str) -> None:
        if self.read_only or self.spec.get("frozen_native") or self._loading:
            return
        if engine not in (PHREEQC, GEMS):
            return
        if self.chemistry.selector.currentText() == engine:
            return
        before = self._collect_spec()
        index = self.chemistry.selector.findText(engine)
        if index < 0:
            return
        self.chemistry.selector.blockSignals(True)
        self.chemistry.selector.setCurrentIndex(index)
        self.chemistry.selector.blockSignals(False)
        self.chemistry.refresh()
        after = self._collect_spec()
        if after != before:
            self.undo_stack.push(_SpecCommand(self, before, after, f"切换化学引擎 → {engine}"))
            self.validation.hide()

    def _collect_spec(self) -> dict:
        from math import isfinite

        def number(text):
            try:
                value = float(text)
                return value if isfinite(value) else None
            except (ValueError, TypeError):
                return None

        spec = copy.deepcopy(self.spec)
        spec["name"] = self.model_name.text().strip() or "未命名模型"
        spec["notes"] = self.notes.text().strip()
        def table_text(table, row, column):
            item = table.item(row,column)
            return item.text().strip() if item else ""

        previous = {str(m["label"]): m for m in spec.get("materials", [])}
        materials = []
        for row, label in enumerate(self._labels()):
            t = self.material_table
            fractions, restricted = {}, []
            for i in range(self.mineral_table.rowCount()):
                name = text(self.mineral_table, i, 0)
                value = text(self.mineral_table, i, 8 + row)
                if value and number(value) != 0.:
                    fractions[name] = number(value)
                zone = self.mineral_table.cellWidget(i, 7)
                if zone and zone.currentData() == label:
                    restricted.append(name)
            raw = t.item(row, 1).data(Qt.UserRole)
            name = text(t, row, 1)
            if isinstance(raw, (list,tuple)) and len(raw)==2 and raw[0]==name:
                name = raw[1]
            materials.append(dict(label=label, name=name,
                material_kind=t.cellWidget(row, 7).currentData(),
                initial_state=t.cellWidget(row, 2).currentData(),
                porosity=number(text(t, row, 3)), throat_fraction=number(text(t, row, 4)),
                permeability_m2=number(text(t, row, 5)), hydraulic_domain=text(t, row, 6),
                solid_mineral_fractions=fractions, interpretation=text(t, row, 8),
                restricted_precipitation_phases=restricted,
                permeability_exponent=number(text(t, row, 10))))
            old = previous.get(label, {})
            if "phase_rules" in old:
                materials[-1]["phase_rules"] = old["phase_rules"]
            if "flow_enabled" in old or text(t, row, 11) == "关闭":
                materials[-1]["flow_enabled"] = text(t, row, 11) == "开启"
        spec["materials"] = materials
        minerals = []
        for row in range(self.mineral_table.rowCount()):
            name = self.mineral_table.item(row, 0)
            if not name or not name.text().strip():
                continue
            role = self.mineral_table.item(row, 1)
            inventory = self.mineral_table.item(row, 2)
            finite = self.mineral_table.item(row, 3)
            permission = self.mineral_table.cellWidget(row,5)
            inventory_value = number(inventory.text()) if inventory else None
            minerals.append({
                "name": name.text().strip(),
                "role": role.text().strip() if role else "reactive",
                "inventory_mol": inventory_value,
                "finite": bool(finite and finite.checkState() == Qt.Checked),
                "molar_volume_m3_mol": number(table_text(self.mineral_table,row,4)),
                "permission": permission.currentData() if permission else "",
            })
            alias = text(self.mineral_table, row, 6)
            if alias and (alias != name.text().strip() or spec.get("gem_ct")):
                minerals[-1]["database_phase"] = alias
        spec["minerals"] = minerals
        spec["stages"] = read_schedule(self.stage_table)
        if self.chemistry.selector.currentText() == GEMS:
            for i, stage in enumerate(spec["stages"]):
                if (spec.get("gem_ct") or {}).get("table", {}).get("balance_basis"):
                    flow = text(self.stage_table, i, 6)
                    if flow:
                        stage["inlet_flow_m3_s"] = number(flow)
                    else:
                        stage.pop("inlet_flow_m3_s", None)
                value = text(self.stage_table, i, 5)
                if not value:
                    stage.pop("pressure_Pa", None)
                    continue
                # Avoid a round-trip through MPa changing an existing point key.
                old = stage.get("pressure_Pa")
                pressure = number(value)
                if type(old) not in (float, int) or old / 1e6 != pressure:
                    stage["pressure_Pa"] = pressure * 1e6 if pressure is not None else None
        spec["solutions"] = copy.deepcopy(self.solutions)
        spec["grid"] = {"nx": self.nx.value(), "ny": self.ny.value(), "nz": self.nz.value()}
        spec["boundary"] = {"inlet": self.inlet.currentText(), "outlet": self.outlet.currentText(),
                            "mode": self.boundary_mode.currentData(),
                            "inlet_flow_m3_s": number(self.inlet_flow.text()),
                            "pressure_drop_Pa": number(self.pressure_drop.text())}
        if self.boundary_mode.currentData() == "darcy":
            spec["boundary"].update(mode="discharge", darcy_m_s=number(self.flux.text()))
        spec["porosity"] = number(self.porosity.text())
        spec["permeability_m2"] = number(self.permeability.text())
        spec["pore_volume_m3"] = number(self.pore_volume.text())
        rock = spec.get("rock") or {}
        rock["name"] = self.rock_name.text().strip()
        spec["rock"] = rock
        spec["gas"] = {
            "enabled": self.gas_enabled.isChecked(),
            "components": ["CO2", "H2O"] if self.gas_enabled.isChecked() else [],
            "partial_pressure_Pa": ({"CO2": self.gas_co2_pa.value()}
                                    if self.gas_enabled.isChecked() else {}),
        }
        spec["kinetics"] = {
            "mode": self.kinetics_mode.currentData(),
            "rate_law": self.rate_law.text().strip() or "none",
        }
        spec["fluid"] = copy.deepcopy(self.initial_water)
        spec["temperature_C"] = number(self.temperature.text())
        spec["pressure_Pa"] = number(self.pressure.text())
        spec["hydraulic_feedback"] = self.feedback.currentData()
        spec["database_id"] = self.database_combo.currentData() or ""
        self.chemistry.apply(spec)
        resolve_stages(spec)
        if self._ct():
            if spec.get("apertures") and any(
                    m.get("throat_fraction") != spec["apertures"]["fractions"][m["label"]]
                    for m in materials if m["label"] in spec["apertures"]["fractions"]):
                spec.pop("apertures")
            detach(spec)
            if self.chemistry.original == self.chemistry.selector.currentText() == PHREEQC:
                derive(spec)
        return spec

    def _preview_input(self):
        self._preview_draft = None
        if not self.spec.get("gem_ct") or self.read_only or self.spec.get("frozen_native"):
            return self.decisions_panel.spec
        from ..core.gem_queue import validate
        draft = self._collect_spec()
        self._preview_draft = draft
        # The adjacent tab may have edited permissions without regenerating.
        # Never solve the previously loaded revision in that situation.
        validate(draft)
        return draft

    def _edit_rules(self):
        from .material_rules import MaterialRules
        before = self._collect_spec()
        if not before["minerals"]:
            QMessageBox.information(self, "分区反应权限", "请先添加矿相")
            return
        dialog = MaterialRules(self, before)
        if dialog.exec() == QDialog.Accepted and dialog.model != before:
            self.undo_stack.push(_SpecCommand(self, before, dialog.model, "分区反应权限"))
        dialog.deleteLater()

    def _ct(self):
        return self.spec.get("authoring_mode") == "ct-conditioned"

    def _labels(self):
        return [text(self.material_table, i, 0) for i in range(self.material_table.rowCount())]

    def _design(self):
        if self.is_dirty():
            if QMessageBox.question(self, "未保存修改", "先保存当前模型，再设计实验？") != QMessageBox.Yes:
                return
            self.save_revision()
            if self.is_dirty():
                return
        self.context.open_tab("experiments", {"revision_id": self.revision_combo.currentData(),
                                              "project_id": self.project_combo.currentData()})

    def _copy_params(self):
        before = self._collect_spec()
        dialog = ParameterCopy(self, before)
        if dialog.exec() == QDialog.Accepted:
            self.undo_stack.push(_SpecCommand(self, before, dialog.result_spec, "复制模型参数"))

    def _calculate_apertures(self):
        from ..core.authoring import calculate_apertures
        spec = self._collect_spec()
        field = self.context.catalog.get_field_set(spec["ct_source"].get("field_set_id", ""))
        if not field:
            QMessageBox.warning(self, "CT", "缺少目标 CT 数据")
            return
        meta = json.loads(field["meta_json"])
        rev = self.revision_combo.currentData()

        def work(progress, cancelled):
            progress(10, "核对 CT 标签，计算共享面孔喉")
            return calculate_apertures(spec, meta)

        def done(result):
            if self.revision_combo.currentData() != rev or self._collect_spec() != spec:
                self.context.notify("模型已变更，请重新计算孔喉")
                return
            after = copy.deepcopy(spec)
            after["apertures"] = result
            for row in after["materials"]:
                if row["label"] in result["fractions"]:
                    row["throat_fraction"] = result["fractions"][row["label"]]
            self.undo_stack.push(_SpecCommand(self, spec, after, "重算 CT 孔喉"))
            self.context.notify("已更新去充填区孔喉体积分数")

        def error(message):
            QMessageBox.warning(self, "CT 孔喉", message)

        tasks = getattr(self.context, "tasks", None)
        if tasks is not None:
            tasks.run("CT 孔喉", work, on_result=done, on_error=error)
        else:
            try:
                done(calculate_apertures(spec, meta))
            except (OSError, ValueError, KeyError) as exc:
                error(str(exc))

    def _show_flux(self, *_):
        from .authoring import number
        if self._loading:
            return
        area = inlet_area(self.spec | {"boundary": {"inlet": self.inlet.currentText()}})
        if self.spec.get("gem_ct") and self.inlet.currentText()=="x-":
            # Preserve the projection's multiplication order for the frozen Q = qA binding.
            area = self.spec["gem_ct"]["model"]["area_m2"]
        darcy = self.boundary_mode.currentData() == "darcy"
        self.flux.setEnabled(darcy)
        self.inlet_flow.setReadOnly(darcy or bool(self.spec.get("frozen_native")))
        self.pressure_drop.setEnabled(self.boundary_mode.currentData() == "pressure")
        self.area.setText(f"{area:.12g} m²" if area else "—")
        if darcy:
            value = number(self.flux.text())
            self.inlet_flow.setText(str(area * value) if area and value is not None else "")

    def _kind_changed(self, i):
        if self._loading:
            return
        t = self.material_table
        value = t.cellWidget(i, 7).currentData()
        if not value:
            return
        caption = KINDS[value]
        if not text(t, i, 1) or text(t, i, 1) in KINDS.values():
            t.item(i, 1).setText(caption)
        if not text(t, i, 8) or text(t, i, 8).startswith("人工指定"):
            t.item(i, 8).setText("人工指定 · " + caption)
        state = {"pore": "observed_void", "fill": "reopened"}.get(value, "retained")
        box = t.cellWidget(i, 2)
        box.setCurrentIndex(box.findData(state))
        if value in ("pore", "fill"):
            self._state_changed(i)
        elif not text(t, i, 6):
            t.cellWidget(i, 6).setCurrentText("可达")
        self._refresh_inventory()

    def _state_changed(self, i):
        if self._loading:
            return
        t = self.material_table
        if t.cellWidget(i, 2).currentData() in ("reopened", "observed_void"):
            t.item(i, 3).setText("1")
            if not text(t, i, 4):
                t.item(i, 4).setText("0")
            t.cellWidget(i, 11).setCurrentText("开启")
            if not text(t, i, 6):
                t.cellWidget(i, 6).setCurrentText("可达")
            if i not in self._saved_solids:
                self._saved_solids[i] = [text(self.mineral_table, j, 8 + i)
                                          for j in range(self.mineral_table.rowCount())]
            self._loading = True
            for j in range(self.mineral_table.rowCount()):
                self.mineral_table.item(j, 8 + i).setText("0")
            self._loading = False
        elif i in self._saved_solids:
            self._loading = True
            for j, amount in enumerate(self._saved_solids.pop(i)):
                self.mineral_table.item(j, 8 + i).setText(amount)
            self._loading = False
        self._refresh_inventory()

    def _show_fractions(self):
        i = max(0, self.material_table.currentRow())
        self.tabs.setCurrentIndex(2)
        self.mineral_table.setCurrentCell(0, i + 8)

    def _refresh_inventory(self, *_):
        if self._loading:
            return
        self.validation.hide()
        self._loading = True
        try:
            spec = self._collect_spec()
            sums = []
            for i, m in enumerate(spec["materials"]):
                values = m["solid_mineral_fractions"].values()
                total = sum(values) if None not in values else None
                empty = m["initial_state"] in ("observed_void", "reopened")
                target = 0 if empty else 1
                for j in range(self.mineral_table.rowCount()):
                    item = self.mineral_table.item(j, 8 + i)
                    if item:
                        if spec.get("gem_ct") or (empty and not m["solid_mineral_fractions"]):
                            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                        else:
                            item.setFlags(item.flags() | Qt.ItemIsEditable)
                shown = "—" if total is None else f"{total:.10g}"
                ok = total is not None and abs(total - target) <= 1e-8
                self.material_table.item(i, 9).setText(shown if ok else f"{shown} / {target}")
                sums.append(f"区 {m['label']} {material_caption(m)}  {shown} / {target}")
            self.inventory_summary.setText("固相分数和     " + "     ·     ".join(sums) if sums else "")
            self.inventory_summary.setWordWrap(True)
            if self._ct():
                for i, m in enumerate(spec["minerals"]):
                    item = self.mineral_table.item(i, 2)
                    if spec.get("chemistry_engine")==GEMS:
                        if not self.read_only:
                            item.setFlags(item.flags() | Qt.ItemIsEditable)
                        continue
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    amount = m["inventory_mol"]
                    item.setText("待核" if amount is None else f"{amount:.10g}")
                    item.setToolTip("\n".join(f"区 {label}  {stock.get(m['name'], 0)} mol"
                                             for label, stock in spec.get("class_inventory_mol", {}).items()))
                for editor, key in ((self.porosity, "porosity"), (self.pore_volume, "pore_volume_m3")):
                    editor.setText(str(spec[key]) if spec[key] is not None else "")
        finally:
            self._loading = False

    def _move_stage(self, delta):
        i = self.stage_table.currentRow()
        j = i + delta
        if i >= 0 and 0 <= j < self.stage_table.rowCount():
            before = self._collect_spec()
            after = copy.deepcopy(before)
            stages = after["stages"]
            stages[i], stages[j] = stages[j], stages[i]
            self.undo_stack.push(_SpecCommand(self, before, after, "调整阶段顺序"))
            self.stage_table.setCurrentCell(j, 0)

    def _use_initial(self):
        name = self.recipe_selector.currentText()
        if name in self.solutions:
            before = self._collect_spec()
            after = copy.deepcopy(before)
            after["fluid"] = dict(self.solutions[name], name=name)
            self.undo_stack.push(_SpecCommand(self, before, after, "选用初始水"))

    def _edit_solution(self, new, initial=False):
        before = self._collect_spec()
        after = copy.deepcopy(before)
        old = self.initial_water.get("name", "") if initial else self.recipe_selector.currentText()
        origin = self.initial_water if initial else self.solutions.get(old, {})
        dialog = SolutionEditor(self, "" if new else old, {} if new else origin)
        if dialog.exec() != QDialog.Accepted:
            return
        name = dialog.name.text().strip()
        recipe = dialog.recipe
        if name != old or new:
            recipe.pop("prepared_solution_sha256", None)
            recipe.pop("source", None)
        if initial:
            after["fluid"] = dict(recipe, name=name)
        else:
            if name in self.solutions and (name != old or new):
                QMessageBox.warning(self, "配方重名", name)
                return
            if not new and old and old != name:
                after["solutions"].pop(old)
                for stage in after["stages"]:
                    if stage["fluid"] == old:
                        stage["fluid"] = name
            after["solutions"][name] = recipe
            resolve_stages(after)
        self.undo_stack.push(_SpecCommand(self, before, after, "编辑配方"))
        if not initial:
            self.recipe_selector.setCurrentText(name)

    def _choose_phase(self):
        i = self.mineral_table.currentRow()
        db = self.context.database_manager.get(self.database_combo.currentData())
        if not db or i < 0:
            return
        names = sorted(json.loads(db["minerals_json"] or "[]"), key=str.casefold)
        current = text(self.mineral_table, i, 6)
        selected = names.index(current) if current in names else 0
        value, ok = QInputDialog.getItem(self, "选择数据库相", text(self.mineral_table, i, 0),
                                         names, selected, True)
        if ok and value in names:
            self.mineral_table.item(i, 6).setText(value)

    # ------------------------------------------------------------------ edits
    def _push(self, before: dict, text: str) -> None:
        after = self._collect_spec()
        if after == before:
            return
        self.undo_stack.push(_SpecCommand(self, before, after, text))

    def _add_mineral(self) -> None:
        before = self._collect_spec()
        database = self.context.database_manager.get(before["database_id"])
        if not database:
            QMessageBox.information(self, "请选择数据库", "先在「储层、热力学与反馈」选择热力学数据库。")
            return
        existing = {row["name"] for row in before["minerals"]}
        names = sorted(set(json.loads(database["minerals_json"] or "[]")) - existing,
                       key=str.casefold)
        if not names:
            QMessageBox.information(self, "没有可添加的矿相", "当前数据库未登记其他矿相。")
            return
        name, ok = QInputDialog.getItem(self, "选择数据库矿相", "矿相", names, 0, True)
        if not ok:
            return
        if name not in names:
            QMessageBox.warning(self, "矿相未登记", "请选择当前数据库中的确切矿相名称。")
            return
        after = copy.deepcopy(before)
        after["minerals"].append(dict(name=name, role="reactive", inventory_mol=0., finite=True,
                                      molar_volume_m3_mol=None, permission="equilibrium"))
        self.undo_stack.push(_SpecCommand(self, before, after, "添加矿物相"))

    def _remove_mineral(self) -> None:
        rows = sorted({index.row() for index in self.mineral_table.selectedIndexes()},
                      reverse=True)
        if not rows:
            return
        before = self._collect_spec()
        for row in rows:
            self.mineral_table.removeRow(row)
        self._push(before, "删除矿物相")

    def _add_stage(self) -> None:
        before = self._collect_spec()
        name, ok = QInputDialog.getItem(self, "添加流体阶段", "边界配方",
                                        list(self.solutions), 0, not self._ct())
        if not ok or not name.strip():
            return
        after = copy.deepcopy(before)
        after["stages"].append(dict(fluid=name.strip(), temperature_C=None, duration_s=None,
                                    transport_steps=None))
        self.undo_stack.push(_SpecCommand(self, before, after, "添加流体阶段"))

    def _remove_stage(self) -> None:
        rows = sorted({index.row() for index in self.stage_table.selectedIndexes()},
                      reverse=True)
        if not rows:
            return
        before = self._collect_spec()
        for row in rows:
            self.stage_table.removeRow(row)
        self._push(before, "删除流体阶段")

    def _minerals_edited(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        self.decisions_panel.clear_preview()
        self._refresh_inventory()
        self.validation.hide()

    def _stages_edited(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        self.decisions_panel.clear_preview()
        self._refresh_inventory()
        if (self.spec.get("gem_ct") or {}).get("table", {}).get("balance_basis"):
            draft = self._collect_spec()
            self.decisions_panel.spec["stages"] = copy.deepcopy(draft["stages"])
            self.decisions_panel._fill_preview_controls()
            self.decisions_panel._fill_bcc()
            self._show_stage_status(draft)
        self.validation.hide()

    def _show_stage_status(self, draft):
        from geochemistry.v250.gem_conditions import required_points
        try:
            points = required_points(draft)
            missing = [f"{t:g} °C / {p/1e6:g} MPa" for key,(t,p) in points.items()
                       if key not in draft["gem_ct"].get("points", {})]
            note = ("待生成　" + "、".join(missing) if missing else
                    "温压点已配置。预览和导出时核对来源与原生文件。")
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            missing = []
            note = f"请修正阶段表　{exc}"
        self.stage_hint.setText(note)
        self.stage_build_button.setToolTip(note)
        self.stage_build_button.setEnabled(bool(missing) and not self.read_only
                                           and not self.spec.get("frozen_native"))

    def _build_stage_points(self):
        from ..core.modeling_workspace import build_stage_points
        if not self.stage_build_button.isEnabled() or self.read_only or self.spec.get("frozen_native"):
            return
        try:
            before = self._collect_spec()
            draft = build_stage_points(before, self.decisions_panel.workspace.root)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            self.stage_hint.setText(f"温压点生成失败，原草稿已保留。请核对来源及配方　{exc}")
            return
        self.undo_stack.push(_SpecCommand(self, before, draft, "生成阶段温压点"))
        self.stage_hint.setText("已生成并核对温压点。请重新预览并另存工作区项目。")

    def undo(self) -> None:
        self.undo_stack.undo()

    def redo(self) -> None:
        self.undo_stack.redo()

    # --------------------------------------------------------------- validate
    def _set_read_only(self) -> None:
        from PySide6.QtWidgets import QAbstractItemView, QComboBox, QPushButton

        for widget in (self.new_revision_button, self.load_template_button,
                       self.mineral_add_button, self.mineral_remove_button,
                       self.stage_add_button, self.stage_remove_button):
            widget.setEnabled(False)
        self.model_name.setEnabled(False)
        self.notes.setEnabled(False)
        for table in (self.material_table, self.mineral_table, self.stage_table):
            table.setEditTriggers(QAbstractItemView.NoEditTriggers)
            for row in range(table.rowCount()):
                for column in range(table.columnCount()):
                    widget = table.cellWidget(row, column)
                    if isinstance(widget, QComboBox):
                        widget.setEnabled(False)
        self.decisions_panel.set_read_only(True)

    def is_dirty(self) -> bool:
        return not self.undo_stack.isClean() or (not self._geo_run and not self.read_only
                and self._collect_spec() != self._clean_spec)

    def mark_clean(self) -> None:
        self.undo_stack.setClean()
        self._clean_spec = {} if self._geo_run else self._collect_spec()

    def validate(self) -> bool:
        if self.spec.get('rm_ht'):
            return True
        if self._geo_run is not None:
            return self._read_geology()
        self.validation.show()
        frozen = self.spec.get("frozen_native") or {}
        if frozen:
            problems: list[str] = []
            model_file = Path(str(frozen.get("model_file") or ""))
            expected = str(frozen.get("model_sha256") or "")
            if not model_file.is_file():
                problems.append(f"冻结原生包模型文件不存在：{model_file}")
            else:
                import hashlib

                actual = hashlib.sha256(model_file.read_bytes()).hexdigest()
                if expected and actual != expected:
                    problems.append(
                        f"冻结原生包模型哈希不符：期望 {expected[:16]}… 实际 {actual[:16]}…")
            for key, label in (("stage_table_branch", "阶段表分支"),
                               ("reference_hydraulics", "参考水力"),
                               ("material_rules", "材料规则"),
                               ("branches", "六条历史计划")):
                if not frozen.get(key):
                    problems.append(f"冻结原生设置缺少{label}")
            if not frozen.get("A0", {}).get("checkpoint"):
                problems.append("冻结原生 A0 检查点未登记")
            if problems:
                self.validation.setText("冻结原生校验未通过：" + "；".join(problems))
                self.validation.setStyleSheet("color:#c53030;")
                return False
            self.validation.setText(
                "校验通过：冻结原生模型（模型哈希与六条历史计划完整；"
                "数据库相容性由原生包 database.dat 保证，不按可编辑模型重新检查）")
            self.validation.setStyleSheet("color:#2f855a;")
            return True
        spec = self._collect_spec()
        problems: list[str] = []
        if spec.get("authoring_mode") == "ct-conditioned" and spec.get("chemistry_engine",PHREEQC)==PHREEQC:
            from ..core.model_inputs import review_model_inputs

            problems.extend(item.message for item in review_model_inputs(spec))
        if not spec["minerals"]:
            problems.append("至少需要一个矿物相")
        if not spec["stages"]:
            problems.append("至少需要一个流体阶段")
        if spec["grid"]["nx"] < 4 or spec["grid"]["ny"] < 4 or spec["grid"]["nz"] < 4:
            problems.append("网格分辨率过小")
        if spec.get("chemistry_engine", PHREEQC) != PHREEQC:
            from ..core import modeling_decisions as _md
            _decisions = spec.get("modeling_decisions") or _md.default_decisions(spec)
            try:
                _issues = _md.check_modeling_issues(spec, _decisions)
                if not _issues.get("ok"):
                    problems.extend(
                        f"建模决策：{x.get('message')}（{', '.join(str(i) for i in (x.get('items') or [])[:5])}）"
                        for x in _issues.get("errors") or [])
            except (ValueError, KeyError, TypeError, OSError) as exc:
                problems.append("建模决策：" + str(exc))
            try:
                info = review(spec)["review"]
                problems.extend(info["warnings"])
            except (ValueError, KeyError, TypeError, OSError) as exc:
                problems.append(str(exc))
            if not problems:
                try:
                    self.chemistry.show_system(spec)
                    from ..core.gem_queue import validate
                    validate(spec)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    problems.append(str(exc))
            if not problems:
                self.validation.setText("校验通过 · GEMS3K 原生体系、CT 与分区权限一致")
                self.validation.setStyleSheet("color:#2f855a;")
                return True
            self.validation.setText("待补全 · " + "；".join(dict.fromkeys(problems)))
            self.validation.setStyleSheet("color:#895208;")
            return False
        if not spec["database_id"]:
            problems.append("尚未选择热力学数据库")
        if problems:
            self.validation.setText("校验未通过：" + "；".join(problems))
            self.validation.setStyleSheet("color:#c53030;")
            return False
        report = self.context.database_manager.compatibility(
            spec["database_id"], phase_names(spec))
        if not report.ok:
            hint = ""
            if "K-Feldspar" in report.missing or "K-feldspar" in report.missing:
                hint = ("（Thermoddem V1.10 以 Microcline 登记钾长石；55R 冻结包也映射为 Microcline。"
                        "请在矿物表的数据库相列选择对应名称）")
            self.validation.setText(
                "数据库相容性检查未通过：" + "、".join(report.missing) + hint)
            self.validation.setStyleSheet("color:#c53030;")
            return False
        warning = ("；注意：" + "；".join(report.substituted)) if report.substituted else ""
        self.validation.setText(
            f"校验通过：{len(spec['minerals'])} 个矿物相 · {len(spec['stages'])} 个阶段 · "
            f"网格 {spec['grid']['nx']}³ · 数据库 {report.database_name}{warning}")
        self.validation.setStyleSheet("color:#2f855a;")
        return True

    # ------------------------------------------------------------------ save
    def save_revision(self) -> None:
        if self._geo_run is not None:
            return
        project_id = self.project_combo.currentData()
        if not project_id:
            QMessageBox.information(self, "缺少项目", "请先选择一个项目。")
            return
        project = self.context.catalog.get_project(str(project_id))
        if not project or not Path(project["store_path"]).resolve().is_relative_to(
                self.context.project_service.projects_dir.resolve()):
            QMessageBox.warning(self, "只读项目", "请在桌面端新建独立科研项目后保存模型。")
            return
        valid = self.validate()
        spec = self._collect_spec()
        selected = self.revision_combo.currentData()
        if selected:
            conflict = revision_conflict(self.context.catalog, str(selected),
                                         self._loaded_content_hash)
            if conflict.get("conflict"):
                answer = QMessageBox.question(
                    self, "模型版本冲突",
                    f"该模型已有更新的版本 {conflict.get('latest_name', '')}"
                    "（可能由另一个窗口保存）。\n"
                    "继续保存会生成新的独立版本，不会覆盖已有版本；"
                    "也可以取消后先载入最新版本。\n\n仍然保存为新版本？",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if answer != QMessageBox.Yes:
                    return
        overwrite = False
        if (selected and not self.read_only and not self._ct()
                and self.chemistry.original == self.chemistry.selector.currentText() == PHREEQC):
            box = QMessageBox(self)
            box.setWindowTitle("保存模型")
            box.setText(
                "请选择保存方式：\n"
                "· 覆盖当前版本：直接更新当前模型草案（被运行或实验引用时不允许覆盖）\n"
                "· 另存为新版本：保留当前版本并追加一个新版本")
            overwrite_button = box.addButton("覆盖当前版本", QMessageBox.AcceptRole)
            new_button = box.addButton("另存为新版本", QMessageBox.ActionRole)
            box.addButton("取消", QMessageBox.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if clicked is overwrite_button:
                overwrite = True
            elif clicked is not new_button:
                return
        if overwrite:
            overwrite_note = self.notes.text().strip() or "模型编辑保存"
            if self.pending_template_source:
                source = self.pending_template_source
                overwrite_note += (f" · 模板来源：{TEMPLATE_KINDS[source['kind']]['label']}"
                                   f"《{source['title']}》")
            try:
                result = overwrite_revision(self.context.catalog, str(selected), spec,
                                            overwrite_note)
            except ValueError as exc:
                QMessageBox.warning(self, "不能覆盖",
                                    f"{exc}\n\n将改为另存为新版本。")
            except KeyError as exc:
                QMessageBox.warning(self, "不能覆盖", str(exc))
            else:
                if self.pending_template_source:
                    merge_revision_meta(self.context.catalog, str(selected), {
                        "model_template": {**self.pending_template_source,
                                           "applied": utc_now()}})
                    self.pending_template_source = None
                self._loaded_content_hash = result["content_hash"]
                self.mark_clean()
                self.context.changed()
                self.context.notify(f"已覆盖模型版本 {self.revision_combo.currentText()}")
                self._load_revision_list()
                index = self.revision_combo.findData(str(selected))
                if index >= 0:
                    self.revision_combo.setCurrentIndex(index)
                return
        models = self.context.catalog.query(
            "SELECT m.id FROM models m JOIN model_revisions r ON r.model_id=m.id "
            "WHERE m.project_id=? AND r.id=?", (project_id,selected or ""))
        if models:
            model_id = models[0]["id"]
        else:
            from ..core.object_model import Model, stable_id

            model_id = stable_id("mdl", str(project_id))
            self.context.catalog.upsert_model(Model(
                id=model_id, project_id=str(project_id), name="model",
                title="反应输运模型", kind="reactive-transport"))
        note = self.notes.text().strip() or self.model_name.text().strip() or "模型编辑保存"
        if self.pending_template_source:
            source = self.pending_template_source
            note = (f"{note} · 模板来源：{TEMPLATE_KINDS[source['kind']]['label']}"
                    f"《{source['title']}》")
        revision = self.context.project_service.create_revision(
            str(project_id), model_id, spec, note=note)
        if self.pending_template_source:
            merge_revision_meta(self.context.catalog, revision.id, {
                "model_template": {**self.pending_template_source, "applied": utc_now()}})
            self.pending_template_source = None
        self._loaded_revision_id = revision.id
        self._loaded_content_hash = revision.content_hash
        self.mark_clean()
        if not self.read_only and not self.fixed_project_id:
            self.context.set_project(str(project_id))
        self.context.changed()
        self.context.notify(f"已保存{'可审阅' if valid else '待补全'}模型版本 {revision.name}")
        self.requested_revision_id = revision.id
        self._load_revision_list()
        index = self.revision_combo.findData(revision.id)
        if index >= 0:
            self.revision_combo.setCurrentIndex(index)

    def compare_with_previous(self) -> None:
        revision_id = self.revision_combo.currentData()
        project_id = self.project_combo.currentData()
        if not revision_id or not project_id:
            QMessageBox.information(self, "缺少版本", "请选择需要比较的模型版本。")
            return
        revisions = self.context.project_service.list_revisions(str(project_id))
        selected = next((row for row in revisions if row["id"] == revision_id),None)
        if selected:
            revisions = sorted((row for row in revisions if row["model_id"] == selected["model_id"]),
                               key=lambda row:row["revision"],reverse=True)
        ids = [revision["id"] for revision in revisions]
        if revision_id not in ids or len(ids) < 2:
            QMessageBox.information(self, "无上一版本", "当前项目只有一个模型版本。")
            return
        index = ids.index(revision_id)
        previous = ids[index + 1] if index + 1 < len(ids) else ids[0]
        if previous == revision_id:
            return
        diff = self.context.project_service.diff_revisions(previous, revision_id)
        dialog = QDialog(self)
        dialog.setWindowTitle(f"模型版本比较：{diff['a']['name']} → {diff['b']['name']}")
        dialog.resize(900, 600)
        layout = QVBoxLayout(dialog)
        summary = QLabel(
            f"变更项 {diff['change_count']} 个 · "
            f"{'科学身份将变化（新运行身份）' if diff['identity_changed'] else '内容哈希一致'}")
        layout.addWidget(summary)
        table = QTableWidget(0, 3)
        table.setHorizontalHeaderLabels(["参数路径", "上一版本", "当前版本"])
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        for change in diff["changes"]:
            row = table.rowCount()
            table.insertRow(row)
            table.setItem(row, 0, QTableWidgetItem(str(change["path"])))
            table.setItem(row, 1, QTableWidgetItem(str(change["from"])))
            table.setItem(row, 2, QTableWidgetItem(str(change["to"])))
        layout.addWidget(table, 1)
        close = QPushButton("关闭")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec()

    def load_template(self) -> None:
        if self._geo_run is not None:
            return
        import json
        from PySide6.QtWidgets import QInputDialog

        rows = [row for row in self.context.catalog.list_templates()
                if row["kind"] in TEMPLATE_KINDS]
        if not rows:
            QMessageBox.information(self, "无模型模板", "尚未保存任何模型模板。")
            return
        labels = [f"{TEMPLATE_KINDS[row['kind']]['label']} · {row['title'] or row['name']}"
                  for row in rows]
        choice, ok = QInputDialog.getItem(self, "载入模型模板", "模板：", labels, 0, False)
        if not ok or not choice:
            return
        row = rows[labels.index(choice)]
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except ValueError:
            QMessageBox.warning(self, "模板无效", "模板内容不是有效 JSON。")
            return
        try:
            merged = apply_template_payload(self._collect_spec(), payload)
        except ValueError as exc:
            QMessageBox.warning(self, "模板不兼容", str(exc))
            return
        for key in ("_template_notes",):
            merged.pop(key, None)
        self._apply_spec(merged)
        self.pending_template_source = {"template_id": row["id"], "kind": row["kind"],
                                        "title": row["title"] or row["name"]}
        kind_label = TEMPLATE_KINDS[row["kind"]]["label"]
        self.validation.setText(
            f"已应用{kind_label}：{row['title'] or row['name']}；"
            "样品相关几何/库存仍需按目标样品确认或重新计算，保存为新版本后生效")
        self.validation.setStyleSheet("color:#2b6cb0;")

    def save_template(self) -> None:
        if self._geo_run is not None:
            return
        from PySide6.QtWidgets import QInputDialog

        labels = [info["label"] for info in TEMPLATE_KINDS.values()]
        kinds = list(TEMPLATE_KINDS)
        label, ok = QInputDialog.getItem(self, "保存模型模板", "模板类型：", labels, 0, False)
        if not ok or not label:
            return
        kind = kinds[labels.index(label)]
        name, ok = QInputDialog.getText(self, "保存模型模板", "模板名称：")
        if not ok or not name.strip():
            return
        payload = template_payload(self._collect_spec(), kind)
        self.context.catalog.save_template(kind, name.strip(), payload, title=name.strip())
        self.context.notify(f"已保存{label}：{name}")

    def _copy_entire_table(self, table, label: str) -> int:
        from PySide6.QtGui import QGuiApplication

        lines = []
        for row in range(table.rowCount()):
            cells = []
            for column in range(table.columnCount()):
                item = table.item(row, column)
                widget = table.cellWidget(row, column)
                if item is not None:
                    cells.append(item.text())
                elif widget is not None and hasattr(widget, "currentText"):
                    cells.append(widget.currentText())
                else:
                    cells.append("")
            lines.append("\t".join(cells))
        QGuiApplication.clipboard().setText("\n".join(lines))
        self.context.notify(f"已复制{label}整表 {len(lines)} 行（TSV）")
        return len(lines)

    def _copy_table_selection(self, table, label: str) -> int:
        from PySide6.QtGui import QGuiApplication

        ranges = table.selectedRanges()
        if not ranges:
            self.context.notify(f"{label}：请先选择要复制的行/单元格")
            return 0
        top = min(r.topRow() for r in ranges)
        bottom = max(r.bottomRow() for r in ranges)
        left = min(r.leftColumn() for r in ranges)
        right = max(r.rightColumn() for r in ranges)
        lines = []
        for row in range(top, bottom + 1):
            cells = []
            for column in range(left, right + 1):
                item = table.item(row, column)
                widget = table.cellWidget(row, column)
                if item is not None:
                    cells.append(item.text())
                elif widget is not None and hasattr(widget, "currentText"):
                    cells.append(widget.currentText())
                else:
                    cells.append("")
            lines.append("\t".join(cells))
        QGuiApplication.clipboard().setText("\n".join(lines))
        self.context.notify(f"已复制{label} {len(lines)} 行（TSV）")
        return len(lines)

    def _append_mineral_row(self, name: str = "") -> None:
        index = self.mineral_table.rowCount()
        self.mineral_table.insertRow(index)
        self.mineral_table.setItem(index, 0, QTableWidgetItem(name))
        self.mineral_table.setItem(index, 1, QTableWidgetItem("reactive"))
        self.mineral_table.setItem(index, 2, QTableWidgetItem("0"))
        finite = QTableWidgetItem("是")
        finite.setFlags(finite.flags() | Qt.ItemIsUserCheckable)
        finite.setCheckState(Qt.Checked)
        self.mineral_table.setItem(index, 3, finite)
        self.mineral_table.setItem(index, 4, QTableWidgetItem(""))
        permission = QComboBox()
        for text, code in (("待选择", ""), ("保留库存", "fixed"), ("平衡", "equilibrium"),
                           ("只溶解", "dissolve_only"), ("只沉淀", "precipitate_only")):
            permission.addItem(text, code)
        self.mineral_table.setCellWidget(index, 5, permission)

    def _append_stage_row(self, fluid: str = "") -> None:
        index = self.stage_table.rowCount()
        self.stage_table.insertRow(index)
        self.stage_table.setItem(index, 0, QTableWidgetItem(fluid))
        for column in (1, 2, 3, 5, 6):
            self.stage_table.setItem(index, column, QTableWidgetItem(""))

    def _ensure_paste_rows(self, table, needed: int) -> None:
        while table.rowCount() < needed:
            if table is self.mineral_table:
                self._append_mineral_row()
            elif table is self.stage_table:
                self._append_stage_row()
            else:
                break

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        from PySide6.QtCore import QEvent

        tables = {self.material_table: "材料类别", self.mineral_table: "矿物配置",
                  self.stage_table: "流体阶段"}
        if obj in tables and event.type() == QEvent.KeyPress:
            if event.modifiers() & Qt.ControlModifier:
                if event.key() == Qt.Key_C:
                    self._copy_table_selection(obj, tables[obj])
                    return True
                if event.key() == Qt.Key_V:
                    self._paste_table_selection(obj, tables[obj])
                    return True
        return super().eventFilter(obj, event)

    def _paste_table_selection(self, table, label: str) -> int:
        from PySide6.QtGui import QGuiApplication
        from PySide6.QtWidgets import QComboBox

        if self.read_only or self.spec.get("frozen_native"):
            self.context.notify("只读对照窗口不能粘贴；请用可编辑窗口或另存为新版本")
            return 0
        text = QGuiApplication.clipboard().text()
        if not text.strip():
            self.context.notify(f"{label}：剪贴板为空")
            return 0
        rows = [line.split("\t") for line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines()]
        if not rows:
            return 0
        start_row = table.currentRow()
        start_col = table.currentColumn()
        if start_row < 0:
            ranges = table.selectedRanges()
            start_row = ranges[0].topRow() if ranges else 0
            start_col = ranges[0].leftColumn() if ranges else 0
        start_row = max(0, start_row)
        start_col = max(0, start_col)
        if not self._ct():
            self._ensure_paste_rows(table, start_row + len(rows))
        before = self._collect_spec()
        written = 0
        for row_offset, values in enumerate(rows):
            row = start_row + row_offset
            if row >= table.rowCount():
                break
            for col_offset, value in enumerate(values):
                column = start_col + col_offset
                if column >= table.columnCount():
                    break
                item = table.item(row, column)
                if item is not None and item.flags() & Qt.ItemIsEditable:
                    item.setText(value)
                    written += 1
                    continue
                widget = table.cellWidget(row, column)
                if isinstance(widget, QComboBox):
                    index = widget.findText(value.strip())
                    if index < 0:
                        index = widget.findData(value.strip())
                    if index >= 0:
                        widget.setCurrentIndex(index)
                        written += 1
                    # unknown text: leave unchanged instead of inventing a value
                    continue
                if item is not None:
                    self.context.notify(f"{label}：第 {row + 1} 行第 {column + 1} 列只读，已跳过")
        if written:
            self.spec = self._collect_spec()
            after = self._collect_spec()
            if after == before:
                self.context.notify(f"{label}：粘贴值与现有值相同，未产生修改")
                return written
            self.undo_stack.push(_SpecCommand(self, before, after, "粘贴参数"))
            self.validation.setText("模型已通过粘贴修改，尚未校验")
            self.context.notify(f"已向{label}粘贴 {written} 个单元格（可撤销）")
        else:
            self.context.notify(f"{label}：没有可写入的单元格")
        return written

    def _install_table_copy(self, table, label: str) -> None:
        from PySide6.QtGui import QKeySequence, QShortcut
        from PySide6.QtWidgets import QMenu

        table.setContextMenuPolicy(Qt.CustomContextMenu)
        table.installEventFilter(self)
        copy_shortcut = QShortcut(QKeySequence.Copy, table)
        copy_shortcut.activated.connect(lambda: self._copy_table_selection(table, label))
        paste_shortcut = QShortcut(QKeySequence.Paste, table)
        paste_shortcut.activated.connect(lambda: self._paste_table_selection(table, label))
        menu = QMenu(table)
        copy_action = menu.addAction("复制所选行（TSV）")
        copy_action.triggered.connect(lambda: self._copy_table_selection(table, label))
        all_action = menu.addAction("复制整表（TSV）")
        all_action.triggered.connect(lambda: self._copy_entire_table(table, label))
        paste_action = menu.addAction("粘贴（TSV）")
        paste_action.triggered.connect(lambda: self._paste_table_selection(table, label))
        table.customContextMenuRequested.connect(
            lambda position: menu.exec(table.viewport().mapToGlobal(position)))
