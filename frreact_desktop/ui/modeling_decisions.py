"""Unified-desktop modeling decisions, BCC, single-cell preview and projects.

This panel is an independent implementation inside the existing desktop shell.
It never launches a solver job or writes formal A0/revision files; all preview
solves are in memory and workspace files live under a caller-selected root.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit,
    QPushButton, QScrollArea, QSpinBox, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core import modeling_decisions as md
from ..core import modeling_workspace as mw

ROOT = Path(__file__).resolve().parents[2]


def _fmt(value, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        if value == 0.0:
            return "0"
        if abs(value) < 1e-3 or abs(value) >= 1e5:
            return f"{value:.{digits}g}"
        return f"{value:.{digits}g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_fmt(x, digits) for x in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _item(text, *, checkable=False, checked=False, data=None):
    entry = QTableWidgetItem(str(text))
    entry.setFlags(entry.flags() & ~Qt.ItemIsEditable)
    if checkable:
        entry.setFlags(entry.flags() | Qt.ItemIsUserCheckable)
        entry.setCheckState(Qt.Checked if checked else Qt.Unchecked)
    if data is not None:
        entry.setData(Qt.UserRole, data)
    return entry


class ModelingDecisionPanel(QWidget):
    """Modeling decisions embedded as a tab of the model editor."""

    draftRequested = Signal(object, str)
    engineRequested = Signal(str)
    statusChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None, *, workspace_root=None):
        super().__init__(parent)
        self.root = Path(workspace_root).expanduser() if workspace_root else (
            ROOT / "var" / "modeling-projects")
        self.workspace = mw.ModelingWorkspace(self.root)
        self.spec: dict = {}
        self.decisions: dict = {}
        self.sources: list[dict] = []
        self.source = None
        self.issues: dict = {}
        self.activity: dict | None = None
        self.bcc: dict | None = None
        self.phase_table: dict | None = None
        self.native_rows: list[dict] = []
        self.preview_result: dict | None = None
        self.preview_input = None
        self.last_project_check: dict | None = None
        self._revision_id = ""
        self._title = ""
        self._notes = ""
        self._read_only = False
        self._loading = False
        self._current_project_path: str | None = None
        self._build_ui()
        self._connect()
        self._set_workspace_label()
        self.refresh_project_list()

    # ------------------------------------------------------------------ build
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.heading = QLabel(
            "建模决策 · 引擎 → 数据源 → 子库/相类 → 元素 IC/价态 → 水相 DC/端元/模型")
        self.heading.setStyleSheet("font-size:15px; font-weight:600;")
        layout.addWidget(self.heading)
        self.flow_note = QLabel(
            "此页沿用固定 CT 耦合流程，不另造 GEMS 独立客户端；"
            "单格预览只在内存中计算，不写正式 A0、请求、端点或检查点。")
        self.flow_note.setWordWrap(True)
        layout.addWidget(self.flow_note)
        self.banner_label = QLabel("等待载入模型修订")
        self.banner_label.setWordWrap(True)
        self.banner_label.setStyleSheet(
            "QLabel{background:#edf2f7;border:1px solid #cbd5e0;padding:4px;}")
        layout.addWidget(self.banner_label)
        self.decision_tabs = QTabWidget()
        layout.addWidget(self.decision_tabs, 1)
        self.decision_tabs.addTab(self._build_source_tab(), "数据源与选择")
        self.decision_tabs.addTab(self._build_activity_tab(), "活度与物性")
        self.decision_tabs.addTab(self._build_bcc_tab(), "BCC 与单格预览")
        self.decision_tabs.addTab(self._build_project_tab(), "项目与导出")
        self.status_label = QLabel("未载入项目")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color:#2d3748;")
        layout.addWidget(self.status_label)

    def _wrap_scroll(self, inner: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.NoFrame)
        area.setWidget(inner)
        return area

    def _build_source_tab(self) -> QWidget:
        inner = QWidget()
        layout = QVBoxLayout(inner)

        engine_box = QGroupBox("1. 引擎、数据源、版本与授权")
        box_layout = QVBoxLayout(engine_box)
        form = QFormLayout()
        self.engine_combo = QComboBox()
        self.engine_combo.addItems(["GEMS3K", "PhreeqcRM"])
        self.source_combo = QComboBox()
        self.source_combo.setMinimumWidth(460)
        form.addRow("引擎（先选）", self.engine_combo)
        form.addRow("数据源（版本/授权/SHA）", self.source_combo)
        box_layout.addLayout(form)
        self.source_info = QLabel("—")
        self.source_info.setWordWrap(True)
        box_layout.addWidget(self.source_info)
        self.invalidation_label = QLabel("—")
        self.invalidation_label.setWordWrap(True)
        self.invalidation_label.setStyleSheet("color:#9c4221;")
        box_layout.addWidget(self.invalidation_label)
        lists = QHBoxLayout()
        sub_group = QGroupBox("子库（实际数据生成）")
        sub_layout = QVBoxLayout(sub_group)
        self.sublibrary_list = QListWidget()
        self.sublibrary_list.setMaximumHeight(120)
        sub_layout.addWidget(self.sublibrary_list)
        lists.addWidget(sub_group)
        class_group = QGroupBox("相类（实际数据生成）")
        class_layout = QVBoxLayout(class_group)
        self.phase_class_list = QListWidget()
        self.phase_class_list.setMaximumHeight(120)
        class_layout.addWidget(self.phase_class_list)
        lists.addWidget(class_group)
        box_layout.addLayout(lists)
        layout.addWidget(engine_box)

        elem_box = QGroupBox("2. 元素 IC、价态与取消依赖（精确指出破坏的供液/矿物/材料）")
        elem_layout = QVBoxLayout(elem_box)
        top = QHBoxLayout()
        self.element_filter = QLineEdit()
        self.element_filter.setPlaceholderText("筛选元素…")
        self.element_count_label = QLabel("—")
        top.addWidget(QLabel("元素筛选"))
        top.addWidget(self.element_filter, 1)
        top.addWidget(self.element_count_label)
        elem_layout.addLayout(top)
        tables = QHBoxLayout()
        self.element_table = QTableWidget(0, 3)
        self.element_table.setHorizontalHeaderLabels(["元素", "保留", "依赖摘要"])
        self.element_table.verticalHeader().setVisible(False)
        self.element_table.setMinimumHeight(180)
        tables.addWidget(self.element_table, 3)
        self.valence_table = QTableWidget(0, 3)
        self.valence_table.setHorizontalHeaderLabels(["元素", "有效价态", "数据源价态"])
        self.valence_table.verticalHeader().setVisible(False)
        self.valence_table.setMinimumHeight(180)
        tables.addWidget(self.valence_table, 2)
        elem_layout.addLayout(tables)
        self.dependency_label = QLabel("—")
        self.dependency_label.setWordWrap(True)
        elem_layout.addWidget(self.dependency_label)
        self.dependency_table = QTableWidget(0, 4)
        self.dependency_table.setHorizontalHeaderLabels(
            ["取消元素", "受影响类别", "对象", "说明/数值"])
        self.dependency_table.verticalHeader().setVisible(False)
        self.dependency_table.setMaximumHeight(150)
        elem_layout.addWidget(self.dependency_table)
        layout.addWidget(elem_box)

        species_box = QGroupBox("3. 水相 DC 与端元（可用项来自实际数据）")
        species_layout = QVBoxLayout(species_box)
        dc_row = QHBoxLayout()
        self.dc_filter = QLineEdit()
        self.dc_filter.setPlaceholderText("筛选水相 DC…")
        self.dc_count_label = QLabel("—")
        dc_row.addWidget(QLabel("DC 筛选"))
        dc_row.addWidget(self.dc_filter, 1)
        dc_row.addWidget(self.dc_count_label)
        species_layout.addLayout(dc_row)
        self.dc_table = QTableWidget(0, 3)
        self.dc_table.setHorizontalHeaderLabels(["保留", "水相 DC 物种", "匹配/备注"])
        self.dc_table.verticalHeader().setVisible(False)
        self.dc_table.setMaximumHeight(200)
        species_layout.addWidget(self.dc_table)
        end_row = QHBoxLayout()
        self.endmember_filter = QLineEdit()
        self.endmember_filter.setPlaceholderText("筛选端元…")
        self.endmember_count_label = QLabel("—")
        end_row.addWidget(QLabel("端元筛选"))
        end_row.addWidget(self.endmember_filter, 1)
        end_row.addWidget(self.endmember_count_label)
        species_layout.addLayout(end_row)
        self.endmember_table = QTableWidget(0, 4)
        self.endmember_table.setHorizontalHeaderLabels(["保留", "端元", "实际记录", "化学式/体积"])
        self.endmember_table.verticalHeader().setVisible(False)
        self.endmember_table.setMaximumHeight(200)
        species_layout.addWidget(self.endmember_table)
        layout.addWidget(species_box)

        model_box = QGroupBox("4. 水相活度模型与气相（存在性与 EOS 分开）")
        model_layout = QGridLayout(model_box)
        self.aqueous_model_combo = QComboBox()
        self.aqueous_model_note = QLabel("—")
        self.aqueous_model_note.setWordWrap(True)
        model_layout.addWidget(QLabel("水相活度模型"), 0, 0)
        model_layout.addWidget(self.aqueous_model_combo, 0, 1)
        model_layout.addWidget(self.aqueous_model_note, 0, 2)
        self.aqueous_params_edit = QLineEdit()
        self.aqueous_params_edit.setPlaceholderText("PMc[0:5] JSON，如 [0,0,0,1,0]")
        self.aqueous_background_edit = QLineEdit()
        self.aqueous_background_edit.setPlaceholderText("背景: NaCl/constant/KCl/NaOH/KOH/none")
        self.aqueous_apply_button = QPushButton("应用水相模型参数")
        model_layout.addWidget(QLabel("水相参数/背景"), 1, 0)
        param_row = QHBoxLayout()
        param_row.addWidget(self.aqueous_params_edit, 2)
        param_row.addWidget(self.aqueous_background_edit, 1)
        param_row.addWidget(self.aqueous_apply_button)
        model_layout.addLayout(param_row, 1, 1, 1, 2)
        self.gas_presence_check = QCheckBox("独立气相存在")
        self.gas_presence_label = QLabel("—")
        self.gas_presence_label.setWordWrap(True)
        model_layout.addWidget(self.gas_presence_check, 2, 0)
        model_layout.addWidget(self.gas_presence_label, 2, 1, 1, 2)
        self.gas_eos_combo = QComboBox()
        self.gas_note = QLabel("—")
        self.gas_note.setWordWrap(True)
        model_layout.addWidget(QLabel("气相 EOS"), 3, 0)
        model_layout.addWidget(self.gas_eos_combo, 3, 1)
        model_layout.addWidget(self.gas_note, 3, 2)
        self.gas_migrate_button = QPushButton("显式迁移旧 P/7 气相记录…")
        self.gas_migrate_button.setEnabled(False)
        model_layout.addWidget(self.gas_migrate_button, 4, 0, 1, 3)
        self.volatile_label = QLabel("—")
        self.volatile_label.setWordWrap(True)
        model_layout.addWidget(self.volatile_label, 5, 0, 1, 3)
        layout.addWidget(model_box)

        issue_box = QGroupBox("5. 不兼容记录、重复标准态、缺失物种")
        issue_layout = QVBoxLayout(issue_box)
        issue_top = QHBoxLayout()
        self.issue_summary_label = QLabel("—")
        self.issue_summary_label.setWordWrap(True)
        self.run_check_button = QPushButton("重新检查并回读")
        issue_top.addWidget(self.issue_summary_label, 1)
        issue_top.addWidget(self.run_check_button)
        issue_layout.addLayout(issue_top)
        self.issues_table = QTableWidget(0, 5)
        self.issues_table.setHorizontalHeaderLabels(
            ["类别", "级别", "范围", "信息", "对象"])
        self.issues_table.verticalHeader().setVisible(False)
        self.issues_table.setMinimumHeight(140)
        issue_layout.addWidget(self.issues_table)
        layout.addWidget(issue_box)

        native_box = QGroupBox("6. 原生包回读（能查看 ≠ 能读取 ≠ 可派发）")
        native_layout = QVBoxLayout(native_box)
        self.native_table = QTableWidget(0, 6)
        self.native_table.setHorizontalHeaderLabels(
            ["包/分组", "状态", "可查看", "可读取", "可派发", "问题"])
        self.native_table.verticalHeader().setVisible(False)
        self.native_table.setMinimumHeight(140)
        native_layout.addWidget(self.native_table)
        ext_row = QHBoxLayout()
        self.external_path_edit = QLineEdit()
        self.external_path_edit.setPlaceholderText(
            "外部原生包 salts.lst 路径（须回读通过才可附加）")
        self.external_read_button = QPushButton("回读外部原生包")
        self.external_choose_button = QPushButton("选择文件…")
        ext_row.addWidget(QLabel("外部原生包"))
        ext_row.addWidget(self.external_path_edit, 1)
        ext_row.addWidget(self.external_choose_button)
        ext_row.addWidget(self.external_read_button)
        native_layout.addLayout(ext_row)
        self.external_status_label = QLabel("尚未回读外部原生包")
        self.external_status_label.setWordWrap(True)
        native_layout.addWidget(self.external_status_label)
        layout.addWidget(native_box)
        layout.addStretch(1)
        return self._wrap_scroll(inner)

    def _build_activity_tab(self) -> QWidget:
        inner = QWidget()
        layout = QVBoxLayout(inner)
        self.activity_summary_label = QLabel("—")
        self.activity_summary_label.setWordWrap(True)
        layout.addWidget(self.activity_summary_label)
        self.tp_label = QLabel("—")
        self.tp_label.setWordWrap(True)
        layout.addWidget(self.tp_label)
        self.gamma_label = QLabel("—")
        self.gamma_label.setWordWrap(True)
        layout.addWidget(self.gamma_label)
        self.gamma_table = QTableWidget(0, 4)
        self.gamma_table.setHorizontalHeaderLabels(
            ["物种/模型", "a0", "b_gamma", "来源/说明"])
        self.gamma_table.verticalHeader().setVisible(False)
        self.gamma_table.setMaximumHeight(170)
        layout.addWidget(self.gamma_table)
        self.background_label = QLabel("—")
        self.background_label.setWordWrap(True)
        layout.addWidget(self.background_label)
        self.neutral_label = QLabel("—")
        self.neutral_label.setWordWrap(True)
        layout.addWidget(self.neutral_label)
        self.water_activity_table = QTableWidget(0, 9)
        self.water_activity_table.setHorizontalHeaderLabels(
            ["供液", "水活度", "pH", "离子强度", "密度 kg/m³", "Cl mol/kgw",
             "自由水 mol", "适用盐度上限", "说明"])
        self.water_activity_table.verticalHeader().setVisible(False)
        self.water_activity_table.setMinimumHeight(130)
        layout.addWidget(self.water_activity_table)
        self.liquid_properties_table = QTableWidget(0, 4)
        self.liquid_properties_table.setHorizontalHeaderLabels(
            ["液相性质", "数值/条目", "计算来源", "独立性/备注"])
        self.liquid_properties_table.verticalHeader().setVisible(False)
        self.liquid_properties_table.setMinimumHeight(170)
        layout.addWidget(self.liquid_properties_table)
        self.gas_props_label = QLabel("—")
        self.gas_props_label.setWordWrap(True)
        layout.addWidget(self.gas_props_label)
        self.volatiles_props_label = QLabel("—")
        self.volatiles_props_label.setWordWrap(True)
        layout.addWidget(self.volatiles_props_label)
        phase_box = QGroupBox("导出相表回读")
        phase_layout = QVBoxLayout(phase_box)
        self.phase_table_label = QLabel("—")
        self.phase_table_label.setWordWrap(True)
        phase_layout.addWidget(self.phase_table_label)
        self.phase_table_table = QTableWidget(0, 5)
        self.phase_table_table.setHorizontalHeaderLabels(
            ["相序", "相名", "类型", "物种数", "记录/说明"])
        self.phase_table_table.verticalHeader().setVisible(False)
        self.phase_table_table.setMinimumHeight(180)
        phase_layout.addWidget(self.phase_table_table)
        layout.addWidget(phase_box)
        layout.addStretch(1)
        return self._wrap_scroll(inner)

    def _build_bcc_tab(self) -> QWidget:
        inner = QWidget()
        layout = QVBoxLayout(inner)
        self.path_label = QLabel()
        self.path_label.setWordWrap(True)
        self.path_label.setTextFormat(Qt.PlainText)
        layout.addWidget(self.path_label)
        self.bcc_summary_label = QLabel("—")
        self.bcc_summary_label.setWordWrap(True)
        layout.addWidget(self.bcc_summary_label)
        self.bcc_closure_label = QLabel("—")
        self.bcc_closure_label.setWordWrap(True)
        layout.addWidget(self.bcc_closure_label)
        layout.addWidget(QLabel("水账（供液组分、native bIC/水活度）"))
        self.bcc_water_table = QTableWidget(0, 9)
        self.bcc_water_table.setHorizontalHeaderLabels(
            ["供液", "来源", "组分和 mol/kgw", "Cl", "水活度", "pH", "离子强度",
             "native bIC/rMB", "说明"])
        self.bcc_water_table.verticalHeader().setVisible(False)
        self.bcc_water_table.setMinimumHeight(140)
        layout.addWidget(self.bcc_water_table)
        layout.addWidget(QLabel("固体账（总库存、各区闭合、体积/化学式、权限）"))
        self.bcc_solid_table = QTableWidget(0, 7)
        self.bcc_solid_table.setHorizontalHeaderLabels(
            ["矿物/端元", "总库存 mol", "各区库存和 mol", "闭合差 mol",
             "摩尔体积 m³/mol", "化学式", "权限"])
        self.bcc_solid_table.verticalHeader().setVisible(False)
        self.bcc_solid_table.setMinimumHeight(200)
        layout.addWidget(self.bcc_solid_table)
        layout.addWidget(QLabel("空间与材料权限账"))
        self.bcc_material_table = QTableWidget(0, 8)
        self.bcc_material_table.setHorizontalHeaderLabels(
            ["CT 区", "名称", "类别", "化学域", "可达", "初始库存 mol",
             "可溶解相", "限域沉淀/位点/孔容"])
        self.bcc_material_table.verticalHeader().setVisible(False)
        self.bcc_material_table.setMinimumHeight(160)
        layout.addWidget(self.bcc_material_table)
        layout.addWidget(QLabel("固定 CT 分区分组"))
        self.bcc_group_table = QTableWidget(0, 6)
        self.bcc_group_table.setHorizontalHeaderLabels(
            ["分组", "组分数", "允许相", "物种数", "系统 SHA-256", "绑定"])
        self.bcc_group_table.verticalHeader().setVisible(False)
        self.bcc_group_table.setMinimumHeight(140)
        layout.addWidget(self.bcc_group_table)

        preview_box = QGroupBox("单格平衡预览（按阶段、域、材料；仅在内存中求解）")
        preview_layout = QVBoxLayout(preview_box)
        controls = QGridLayout()
        self.preview_stage_combo = QComboBox()
        self.preview_domain_combo = QComboBox()
        self.preview_domain_combo.addItem("mobile", "mobile")
        self.preview_domain_combo.addItem("film", "film")
        self.preview_material_combo = QComboBox()
        self.preview_cell_spin = QSpinBox()
        self.preview_cell_spin.setRange(0, 10**9)
        self.preview_panel_combo = QComboBox()
        self.preview_panel_combo.addItem("initial · 完整初态（格水+格固相）", "initial")
        self.preview_panel_combo.addItem("feed · 进液单独试算（无固相进液包）", "feed")
        self.preview_panel_combo.addItem("exchange · 假设换液（进液水+格固相）", "exchange")
        self.preview_button = QPushButton("运行单格平衡预览")
        self.preview_save_button = QPushButton("保存预览 JSON 到工作区")
        controls.addWidget(QLabel("阶段/供液"), 0, 0)
        controls.addWidget(self.preview_stage_combo, 0, 1)
        controls.addWidget(QLabel("域"), 0, 2)
        controls.addWidget(self.preview_domain_combo, 0, 3)
        controls.addWidget(QLabel("材料"), 0, 4)
        controls.addWidget(self.preview_material_combo, 0, 5)
        controls.addWidget(QLabel("cell_id"), 0, 6)
        controls.addWidget(self.preview_cell_spin, 0, 7)
        controls.addWidget(QLabel("预览面板"), 1, 0)
        controls.addWidget(self.preview_panel_combo, 1, 1, 1, 3)
        controls.addWidget(self.preview_button, 2, 0, 1, 2)
        controls.addWidget(self.preview_save_button, 2, 2, 1, 2)
        preview_layout.addLayout(controls)
        self.preview_summary_label = QLabel("尚未运行单格预览")
        self.preview_summary_label.setWordWrap(True)
        preview_layout.addWidget(self.preview_summary_label)
        self.preview_location_label = QLabel("失败定位：尚未运行单格预览")
        self.preview_location_label.setWordWrap(True)
        self.preview_location_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        preview_layout.addWidget(self.preview_location_label)
        self.preview_equivalence_label = QLabel("尚未运行单格预览")
        self.preview_equivalence_label.setWordWrap(True)
        preview_layout.addWidget(self.preview_equivalence_label)
        self.preview_amounts_label = QLabel("—")
        self.preview_amounts_label.setWordWrap(True)
        preview_layout.addWidget(self.preview_amounts_label)
        self.preview_mass_label = QLabel("—")
        preview_layout.addWidget(self.preview_mass_label)
        self.preview_volume_label = QLabel("—")
        preview_layout.addWidget(self.preview_volume_label)
        self.preview_constraints_label = QLabel("—")
        self.preview_constraints_label.setWordWrap(True)
        preview_layout.addWidget(self.preview_constraints_label)
        self.preview_ic_table = QTableWidget(0, 4)
        self.preview_ic_table.setHorizontalHeaderLabels(
            ["有效 IC", "输入 mol/kgw", "bIC", "备注"])
        self.preview_ic_table.verticalHeader().setVisible(False)
        self.preview_ic_table.setMinimumHeight(150)
        preview_layout.addWidget(self.preview_ic_table)
        self.preview_dc_table = QTableWidget(0, 3)
        self.preview_dc_table.setHorizontalHeaderLabels(
            ["相/相态", "DC 物种", "mol/kgw"])
        self.preview_dc_table.verticalHeader().setVisible(False)
        self.preview_dc_table.setMinimumHeight(150)
        preview_layout.addWidget(self.preview_dc_table)
        self.preview_residuals_table = QTableWidget(0, 3)
        self.preview_residuals_table.setHorizontalHeaderLabels(
            ["残差/检查项", "数值", "通过"])
        self.preview_residuals_table.verticalHeader().setVisible(False)
        self.preview_residuals_table.setMinimumHeight(130)
        preview_layout.addWidget(self.preview_residuals_table)
        self.preview_saturation_table = QTableWidget(0, 10)
        self.preview_saturation_table.setHorizontalHeaderLabels(
            ["相", "在分区", "量 mol/kgw", "饱和指数 SI", "状态", "库存 mol/kgw",
             "下限 mol/kgw", "上限 mol/kgw", "权限", "缺相/权限原因"])
        self.preview_saturation_table.verticalHeader().setVisible(False)
        self.preview_saturation_table.setMinimumHeight(200)
        preview_layout.addWidget(self.preview_saturation_table)
        self.preview_missing_label = QLabel("—")
        self.preview_missing_label.setWordWrap(True)
        preview_layout.addWidget(self.preview_missing_label)
        layout.addWidget(preview_box)
        layout.addStretch(1)
        return self._wrap_scroll(inner)

    def _build_project_tab(self) -> QWidget:
        inner = QWidget()
        layout = QVBoxLayout(inner)
        box = QGroupBox("工作区项目（新建/保存/关闭重开/查错/恢复；可兼容读取旧项目）")
        form = QGridLayout(box)
        self.workspace_root_label = QLabel("—")
        self.workspace_root_label.setWordWrap(True)
        form.addWidget(QLabel("工作区根目录"), 0, 0)
        form.addWidget(self.workspace_root_label, 0, 1, 1, 3)
        self.project_name_edit = QLineEdit()
        self.project_name_edit.setPlaceholderText("项目名称")
        self.project_notes_edit = QLineEdit()
        self.project_notes_edit.setPlaceholderText("项目说明 / 科研目的")
        form.addWidget(QLabel("项目名称"), 1, 0)
        form.addWidget(self.project_name_edit, 1, 1)
        form.addWidget(QLabel("说明"), 1, 2)
        form.addWidget(self.project_notes_edit, 1, 3)
        self.project_path_edit = QLineEdit()
        self.project_path_edit.setPlaceholderText("项目文件路径（留空使用工作区自动路径）")
        form.addWidget(QLabel("项目路径"), 2, 0)
        form.addWidget(self.project_path_edit, 2, 1, 1, 3)
        self.project_combo = QComboBox()
        self.project_combo.setMinimumWidth(360)
        form.addWidget(QLabel("工作区项目"), 3, 0)
        form.addWidget(self.project_combo, 3, 1, 1, 2)
        self.refresh_projects_button = QPushButton("刷新列表")
        form.addWidget(self.refresh_projects_button, 3, 3)
        buttons = QHBoxLayout()
        self.new_project_button = QPushButton("新建工作区项目")
        self.save_project_button = QPushButton("保存项目")
        self.open_project_button = QPushButton("打开所选/路径")
        self.open_project_file_button = QPushButton("打开文件…")
        self.close_project_button = QPushButton("关闭项目")
        self.check_project_button = QPushButton("检查项目")
        self.recover_project_button = QPushButton("从 .bak 恢复")
        for button in (self.new_project_button, self.save_project_button,
                       self.open_project_button, self.open_project_file_button,
                       self.close_project_button, self.check_project_button,
                       self.recover_project_button):
            buttons.addWidget(button)
        form.addLayout(buttons, 4, 0, 1, 4)
        self.project_status_label = QLabel("尚未打开工作区项目")
        self.project_status_label.setWordWrap(True)
        form.addWidget(self.project_status_label, 5, 0, 1, 4)
        self.import_path_button = QPushButton("导入 GEMS 阶段模型")
        self.export_path_button = QPushButton("导出模型与阶段摘要")
        form.addWidget(self.import_path_button, 6, 0, 1, 2)
        form.addWidget(self.export_path_button, 6, 2, 1, 2)
        self.import_path_button.clicked.connect(lambda: self.stage_file(False))
        self.export_path_button.clicked.connect(lambda: self.stage_file(True))
        export_row = QHBoxLayout()
        self.export_dataset_edit = QLineEdit()
        self.export_dataset_edit.setPlaceholderText("导出数据集名（默认项目名）")
        self.export_cell_spin = QSpinBox()
        self.export_cell_spin.setRange(-1, 15624)
        self.export_cell_spin.setValue(-1)
        self.export_cell_spin.setToolTip("-1 表示导出全部 15,625 格；≥0 表示单格")
        self.export_cells_button = QPushButton("逐格导出 CSV")
        export_row.addWidget(QLabel("数据集"))
        export_row.addWidget(self.export_dataset_edit, 1)
        export_row.addWidget(QLabel("cell_id（-1=全部）"))
        export_row.addWidget(self.export_cell_spin)
        export_row.addWidget(self.export_cells_button)
        form.addLayout(export_row, 7, 0, 1, 4)
        self.export_status_label = QLabel("尚未导出逐格 CSV")
        self.export_status_label.setWordWrap(True)
        form.addWidget(self.export_status_label, 8, 0, 1, 4)
        layout.addWidget(box)
        layout.addWidget(QLabel("工作区操作记录（只读；不写正式账本/A0）"))
        self.project_log = QPlainTextEdit()
        self.project_log.setReadOnly(True)
        self.project_log.setMinimumHeight(240)
        layout.addWidget(self.project_log, 1)
        return self._wrap_scroll(inner)

    def _connect(self) -> None:
        self.engine_combo.currentTextChanged.connect(self._on_engine_combo)
        self.source_combo.currentIndexChanged.connect(self._on_source_combo)
        self.sublibrary_list.itemChanged.connect(self._on_sublibrary_changed)
        self.phase_class_list.itemChanged.connect(self._on_phase_class_changed)
        self.element_table.itemChanged.connect(self._on_element_changed)
        self.element_filter.textChanged.connect(self._filter_elements)
        self.dc_table.itemChanged.connect(self._on_dc_changed)
        self.dc_filter.textChanged.connect(self._filter_dc)
        self.endmember_table.itemChanged.connect(self._on_endmember_changed)
        self.endmember_filter.textChanged.connect(self._filter_endmembers)
        self.aqueous_model_combo.currentIndexChanged.connect(self._on_aqueous_combo)
        self.aqueous_apply_button.clicked.connect(self._on_apply_aqueous_params)
        self.aqueous_params_edit.returnPressed.connect(self._on_apply_aqueous_params)
        self.gas_presence_check.toggled.connect(self._on_gas_presence_toggled)
        self.gas_eos_combo.currentIndexChanged.connect(self._on_gas_eos_combo)
        self.gas_migrate_button.clicked.connect(self._on_gas_migrate_clicked)
        self.run_check_button.clicked.connect(self._on_run_check_clicked)
        self.external_read_button.clicked.connect(self._on_read_external_clicked)
        self.external_choose_button.clicked.connect(self._choose_external_file)
        for control in (self.preview_stage_combo, self.preview_panel_combo,
                        self.preview_material_combo, self.preview_domain_combo):
            control.currentIndexChanged.connect(self.clear_preview)
        self.preview_panel_combo.currentIndexChanged.connect(self._show_preview_basis)
        self.preview_cell_spin.valueChanged.connect(self.clear_preview)
        self.preview_button.clicked.connect(self._on_preview_clicked)
        self.preview_save_button.clicked.connect(self._on_save_preview_clicked)
        self.new_project_button.clicked.connect(lambda: self.new_workspace_project())
        self.save_project_button.clicked.connect(lambda: self.save_workspace_project())
        self.open_project_button.clicked.connect(self._on_open_project_clicked)
        self.open_project_file_button.clicked.connect(self._choose_open_project)
        self.close_project_button.clicked.connect(lambda: self.close_workspace_project())
        self.check_project_button.clicked.connect(lambda: self.check_workspace_project())
        self.recover_project_button.clicked.connect(lambda: self.recover_workspace_project())
        self.refresh_projects_button.clicked.connect(self.refresh_project_list)
        self.export_cells_button.clicked.connect(self._on_export_cells_clicked)

    # -------------------------------------------------------------- panel API
    def set_workspace_root(self, path) -> None:
        self.root = Path(path).expanduser()
        self.workspace = mw.ModelingWorkspace(self.root)
        self._current_project_path = None
        self._set_workspace_label()
        self.refresh_project_list()
        self._project_log(f"工作区根目录切换为 {self.root}")

    def set_workspace(self, workspace: mw.ModelingWorkspace) -> None:
        self.workspace = workspace
        self.root = Path(workspace.root)
        self._current_project_path = None
        self._set_workspace_label()
        self.refresh_project_list()

    def set_read_only(self, read_only: bool) -> None:
        self._read_only = bool(read_only)
        for widget in (self.engine_combo, self.source_combo, self.sublibrary_list,
                       self.phase_class_list, self.element_table, self.dc_table,
                       self.endmember_table, self.aqueous_model_combo,
                       self.aqueous_params_edit, self.aqueous_background_edit,
                       self.aqueous_apply_button, self.gas_migrate_button,
                       self.gas_presence_check,
                       self.external_read_button, self.external_choose_button,
                       self.new_project_button, self.save_project_button,
                       self.recover_project_button, self.export_cells_button, self.import_path_button, self.export_path_button,
                       self.preview_save_button):
            widget.setEnabled(not self._read_only)
        gas_enabled = bool((self.decisions.get("gas") or {}).get("enabled"))
        self.gas_eos_combo.setEnabled(gas_enabled and not self._read_only)
        if (self.spec.get("gem_ct") or {}).get("table", {}).get("balance_basis"):
            self.gas_presence_check.setEnabled(False)
            self.gas_presence_check.setToolTip("此 CT 模型要求单液相。含气体系请另建独立单格。")
        else:
            self.gas_presence_check.setToolTip("")
        if self._read_only:
            self.engine_combo.setToolTip("只读修订：浏览决策，不保存修改")
        else:
            self.engine_combo.setToolTip("")

    def load_spec(self, spec: dict, *, revision_id: str | None = None,
                  title: str | None = None, notes: str | None = None,
                  read_only: bool = False) -> dict:
        """Load a revision/in-memory draft without writing any formal file."""
        self._loading = True
        try:
            self.spec = copy.deepcopy(spec) if isinstance(spec, dict) else {}
            self.decisions = md.default_decisions(self.spec)
            self._table_rows_cache = None
            self.clear_preview()
            if revision_id is not None:
                self._revision_id = str(revision_id or "")
            if title is not None:
                self._title = str(title or "")
            if notes is not None:
                self._notes = str(notes or "")
            self._read_only = bool(read_only)
            self.sources = md.list_data_sources(self.spec)
            src_id = self.decisions.get("data_source_id")
            self.source = self._source_by_id(src_id) if src_id else None
            if self.source is None:
                self.source = next((s for s in self.sources
                                    if s.get("engine") == self.decisions.get("engine")), None)
            self._fill_engine_and_sources()
            self._fill_selection_lists()
            self._fill_elements()
            self._fill_dc_endmembers()
            self._fill_models_and_gas()
            self._fill_preview_controls()
            self._fill_workspace_fields()
            self._refresh_derived()
        finally:
            self._loading = False
        self.set_read_only(read_only)
        return self.decisions

    # ----------------------------------------------------------- enumeration
    def _source_by_id(self, source_id):
        return next((s for s in self.sources if s.get("id") == source_id), None)

    def _effective_source(self):
        if self.source is not None:
            return self.source
        sid = self.decisions.get("data_source_id")
        return self._source_by_id(sid) if sid else None

    def _fill_engine_and_sources(self) -> None:
        engine = self.decisions.get("engine") or self.spec.get("chemistry_engine") or "GEMS3K"
        self.engine_combo.blockSignals(True)
        idx = self.engine_combo.findText(engine)
        if idx >= 0:
            self.engine_combo.setCurrentIndex(idx)
        self.engine_combo.blockSignals(False)
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        for source in self.sources:
            label = (f"{source.get('id')} · {source.get('title') or source.get('name')} · "
                     f"{source.get('version') or '版本未记录'} · "
                     f"{(source.get('license') or '授权未记录')[:42]}")
            self.source_combo.addItem(label, source.get("id"))
            item = self.source_combo.model().item(self.source_combo.count()-1)
            if source.get("engine") and source["engine"] != self.decisions.get("engine"):
                item.setEnabled(False)
                item.setToolTip("请先切换到对应的化学引擎")
            elif (self.spec.get("gem_ct") or {}).get("table", {}).get("balance_basis"):
                from ..core.gem_source_registry import supports
                if not supports(source, "ct_projection"):
                    item.setEnabled(False)
                    item.setToolTip("此来源未登记 CT 编译能力，请在独立单格设计中查看其适用范围")
        sid = self.decisions.get("data_source_id")
        if sid and self.source_combo.findData(sid) < 0:
            self.source_combo.addItem(f"{sid}（未在本地数据源清单中找到）", sid)
        if sid:
            index = self.source_combo.findData(sid)
            if index >= 0:
                self.source_combo.setCurrentIndex(index)
        self.source_combo.blockSignals(False)
        self._fill_source_info()

    def _fill_source_info(self) -> None:
        src = self._effective_source()
        md_src = self.decisions.get("data_source") or {}
        if src:
            counts = []
            for c in src.get("phase_classes") or []:
                counts.append(f"{c.get('label') or c.get('id')} {c.get('count')}")
            lines = [
                f"数据源：{src.get('id')} · {src.get('title') or src.get('name')}",
                f"版本：{src.get('version') or '未记录'}",
                f"授权：{src.get('license') or '未记录'}",
                f"路径：{src.get('path')}",
                f"SHA-256：{src.get('sha256')}",
                f"实际规模：{'；'.join(counts) if counts else '—'}",
            ]
            for lc in src.get("license_components") or []:
                lines.append(f"授权组成：{lc.get('component')} — {lc.get('license')}"
                             f"（{lc.get('evidence')}）")
            self.source_info.setText("\n".join(lines))
        elif md_src:
            self.source_info.setText(
                f"数据源：{md_src.get('id')} · 版本 {md_src.get('version')} · "
                f"授权 {md_src.get('license')}\n路径：{md_src.get('path')}\n"
                f"SHA-256：{md_src.get('sha256')}（本地文件未找到）")
        else:
            self.source_info.setText("没有可用的数据源记录")
        inv = self.decisions.get("invalidated_native") or []
        native_valid = self.decisions.get("native_valid", True)
        if inv:
            last = inv[-1]
            self.invalidation_label.setText(
                f"原生包已失效：{last.get('reason')} {_fmt(last.get('details'))}；"
                f"失效包 {len(last.get('invalidated') or [])} 个，须重新生成后回读。")
        elif native_valid is False:
            self.invalidation_label.setText("原生包已标记失效，须回读/重新生成。")
        else:
            rows = self.native_rows
            disp = sum(1 for r in rows if r.get("dispatchable"))
            readable = sum(1 for r in rows if r.get("readable"))
            self.invalidation_label.setText(
                f"原生包有效状态：可派发 {disp} / 可读取 {readable} / 共 {len(rows)}；"
                f"当前数据源 {self.decisions.get('data_source_id') or '—'}")

    def _fill_selection_lists(self) -> None:
        src = self._effective_source() or {}
        selected_sub = set(self.decisions.get("sublibraries") or [])
        self.sublibrary_list.blockSignals(True)
        self.sublibrary_list.clear()
        subs = src.get("sublibrary_summary") or [
            dict(id=x, label=x, count=None) for x in (src.get("sublibraries") or [])]
        for sub in subs:
            sid = sub.get("id") or sub.get("name")
            label = f"{sub.get('label') or sid} · {sub.get('count', '—')}"
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, sid)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if sid in selected_sub else Qt.Unchecked)
            self.sublibrary_list.addItem(item)
        self.sublibrary_list.blockSignals(False)
        selected_cls = set(self.decisions.get("phase_classes") or [])
        self.phase_class_list.blockSignals(True)
        self.phase_class_list.clear()
        for cls in src.get("phase_classes") or []:
            cid = cls.get("id")
            item = QListWidgetItem(f"{cls.get('label') or cid} · {cls.get('count', '—')}")
            item.setData(Qt.UserRole, cid)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if cid in selected_cls else Qt.Unchecked)
            self.phase_class_list.addItem(item)
        self.phase_class_list.blockSignals(False)

    def _element_summary(self, element: str) -> str:
        try:
            dep = md.element_dependencies(self.spec, element)
        except (KeyError, ValueError, TypeError):
            return "依赖无法计算"
        bits = []
        if dep.get("feeds"):
            bits.append(f"供液 {len(dep['feeds'])}")
        if dep.get("minerals"):
            bits.append(f"矿物 {len(dep['minerals'])}")
        if dep.get("materials"):
            bits.append(f"材料 {len(dep['materials'])}")
        if dep.get("groups"):
            bits.append(f"分区组 {len(dep['groups'])}")
        bits.append(f"水相物种 {dep.get('species_count', 0)}")
        return "；".join(bits) if bits else "无依赖"

    def _fill_elements(self) -> None:
        available = list(self.decisions.get("elements_available") or [])
        selected = set(self.decisions.get("elements") or [])
        self.element_table.blockSignals(True)
        self.element_table.setRowCount(len(available))
        for row, element in enumerate(available):
            check = _item("", checkable=True, checked=(element in selected), data=element)
            plan = self.spec.get("gem_ct") or {}
            if plan.get("table", {}).get("balance_basis"):
                used = [k for k, water in (plan.get("waters") or {}).items()
                            if (water.get("inventory") or {}).get(element)]
                if element in {"H","O"} or used:
                    check.setFlags(check.flags() & ~Qt.ItemIsEnabled)
                    check.setToolTip("有限氧化还原要求显式守恒 H 和 O" if element in {"H","O"}
                                     else "移除前请先修改相关配方　" + "、".join(used))
            self.element_table.setItem(row, 0, _item(element, data=element))
            self.element_table.setItem(row, 1, check)
            self.element_table.setItem(row, 2, _item(self._element_summary(element)))
        self.element_table.blockSignals(False)
        self.element_count_label.setText(
            f"保留 {len(selected & set(available))} / 可用 {len(available)}")
        self._fill_valence()
        self._filter_elements()

    def _fill_valence(self) -> None:
        available = self.decisions.get("valence_available") or {}
        chosen = self.decisions.get("valence") or {}
        self.valence_table.setRowCount(len(available))
        for row, (element, val) in enumerate(available.items()):
            self.valence_table.setItem(row, 0, _item(element))
            self.valence_table.setItem(row, 1, _item(_fmt(chosen.get(element, val))))
            self.valence_table.setItem(row, 2, _item(_fmt(val)))

    def _fill_dc_endmembers(self) -> None:
        available_dc = list(self.decisions.get("aqueous_dc_available") or [])
        selected_dc = set(self.decisions.get("aqueous_dc") or [])
        self.dc_table.blockSignals(True)
        self.dc_table.setRowCount(len(available_dc))
        selected_el = set(self.decisions.get("elements") or [])
        for row, species in enumerate(available_dc):
            self.dc_table.setItem(row, 0, _item(
                "", checkable=True, checked=(species in selected_dc), data=species))
            self.dc_table.setItem(row, 1, _item(species))
            # Match note from exported table if present.
            matched = [r for r in (self._table_rows_cached() or [])
                       if r.get("state") == "Aqueous" and r.get("key") == species]
            note = "在导出相表" if matched else "仅数据源记录"
            atoms = (matched[0].get("atoms") or {}) if matched else {}
            if atoms and selected_el:
                missing = [e for e in atoms if e not in selected_el and e not in ("O",)]
                if missing:
                    note += f"；含未选元素 {','.join(missing)}"
            self.dc_table.setItem(row, 2, _item(note))
        self.dc_table.blockSignals(False)
        self.dc_count_label.setText(
            f"保留 {len(selected_dc & set(available_dc))} / 可用 {len(available_dc)}")
        available_end = list(self.decisions.get("endmembers_available") or [])
        selected_end = set(self.decisions.get("endmembers") or [])
        rows_by_key = {}
        for r in self._table_rows_cached() or []:
            if r.get("state") == "Solid":
                rows_by_key[r.get("key")] = r
                rows_by_key[r.get("label")] = r
        self.endmember_table.blockSignals(True)
        self.endmember_table.setRowCount(len(available_end))
        for row, mineral in enumerate(available_end):
            self.endmember_table.setItem(row, 0, _item(
                "", checkable=True, checked=(mineral in selected_end), data=mineral))
            self.endmember_table.setItem(row, 1, _item(mineral))
            rec = rows_by_key.get(mineral)
            self.endmember_table.setItem(row, 2, _item("在导出相表" if rec else "仅数据源记录"))
            if rec:
                formula = rec.get("label") or rec.get("key")
                atoms = rec.get("atoms") or {}
                vol = rec.get("molar_volume_m3_mol")
                self.endmember_table.setItem(
                    row, 3, _item(f"{formula}; atoms={_fmt(atoms)}; V={_fmt(vol)}"))
            else:
                self.endmember_table.setItem(row, 3, _item("—"))
        self.endmember_table.blockSignals(False)
        self.endmember_count_label.setText(
            f"保留 {len(selected_end & set(available_end))} / 可用 {len(available_end)}")
        self._filter_dc()
        self._filter_endmembers()

    def _table_rows_cached(self):
        cached = getattr(self, "_table_rows_cache", None)
        if cached is None:
            try:
                cached = md._table_rows(self.spec)
            except (KeyError, TypeError, ValueError, AttributeError):
                cached = []
            self._table_rows_cache = cached
        return cached

    def _fill_models_and_gas(self) -> None:
        current_code = ((self.decisions.get("aqueous_model") or {}).get("code")
                        or md.get_acode(self.decisions or self.spec))
        self.aqueous_model_combo.blockSignals(True)
        self.aqueous_model_combo.clear()
        for code in md.AQUEOS:
            desc = md.aqueous_model_descriptor(code)
            self.aqueous_model_combo.addItem(
                f"{code} · {desc.get('name')} (max I={desc.get('guidance_max_I')})", code)
            plan = self.spec.get("gem_ct") or {}
            if plan.get("table", {}).get("balance_basis"):
                from geochemistry.v250.gem_design import generic_model
                if not desc.get("supported") or (not generic_model(plan["model"]) and code != "H"):
                    item = self.aqueous_model_combo.model().item(self.aqueous_model_combo.count()-1)
                    item.setEnabled(False)
                    item.setToolTip("当前固定 CT 仅支持 H，请在通用设计中配置其他模型"
                                    if desc.get("supported") else desc.get("note"))
        idx = self.aqueous_model_combo.findData(current_code)
        if idx >= 0:
            self.aqueous_model_combo.setCurrentIndex(idx)
        self.aqueous_model_combo.blockSignals(False)
        desc = md.aqueous_model_descriptor(current_code)
        am = self.decisions.get("aqueous_model") or {}
        eff = am.get("effective") or {}
        extra = []
        if eff:
            extra.append(
                f"实际原生 IPM: {eff.get('code')}/{eff.get('name')} · sMod={_fmt(eff.get('raw_sMod'))} · "
                f"PMc={_fmt(eff.get('raw_PMc'))} · 背景={eff.get('background')} · "
                f"来源={(eff.get('source') or {}).get('id')}/{(eff.get('source') or {}).get('version')}/"
                f"{str((eff.get('source') or {}).get('sha256'))[:12]}")
        if am.get("conflict"):
            extra.append("冲突: 请求=" + str(am.get("requested_code")) + " 实际=" +
                         str(eff.get("code")) + "；" + str(am.get("conflict_reason")))
            if am.get("revision_entry"):
                extra.append("修订入口: " + str(am["revision_entry"].get("reason")))
        elif am.get("conflict_reason"):
            extra.append("阻断: " + str(am.get("conflict_reason")))
        if am.get("params") is not None:
            extra.append("请求参数=" + _fmt(am.get("params")) +
                         " 背景=" + str(am.get("background")) +
                         " 模式=" + str(am.get("mode")))
        if am.get("parameter_error"):
            extra.append("参数错误: " + str(am.get("parameter_error")))
        if am.get("parameter_warnings"):
            extra.append("参数警告: " + "；".join(am.get("parameter_warnings")))
        self.aqueous_model_note.setText(
            f"{desc.get('family')} · key={desc.get('key')} · "
            f"适用盐度提示 I≤{desc.get('guidance_max_I')} · {desc.get('note')} · " + " · ".join(extra))
        self.aqueous_params_edit.blockSignals(True)
        self.aqueous_background_edit.blockSignals(True)
        self.aqueous_params_edit.setText(json.dumps(am.get("params"))
                                         if am.get("params") is not None else "")
        self.aqueous_background_edit.setText(str(am.get("background") or ""))
        self.aqueous_params_edit.blockSignals(False)
        self.aqueous_background_edit.blockSignals(False)
        gas = self.decisions.get("gas") or {}
        enabled = bool(gas.get("enabled"))
        self.gas_presence_check.blockSignals(True)
        self.gas_presence_check.setChecked(enabled)
        self.gas_presence_check.blockSignals(False)
        info = md.gas_eos_available_for(enabled, gas.get("eos"),
                                        record=(gas if enabled else None))
        self.gas_presence_label.setText(
            f"独立气相：{'存在' if enabled else '关闭（固定 CT 单液相）'}；"
            f"声明气相记录 {len((self._effective_source() or {}).get('gas_phases') or [])} 个；"
            f"分区声明 {len((self.spec.get('gem_ct') or {}).get('model', {}).get('gas_phases') or []) if isinstance(self.spec.get('gem_ct'), dict) else 0} 个")
        self.gas_eos_combo.blockSignals(True)
        self.gas_eos_combo.clear()
        for code in md.GAS_EOS:
            descend = md.gas_eos_descriptor(code, gas_enabled=enabled)
            self.gas_eos_combo.addItem(
                f"{code} · {descend.get('name')} · {descend.get('key')}", code)
        eff_code = info.get("code") or "-"
        idx = self.gas_eos_combo.findData(eff_code)
        if idx >= 0:
            self.gas_eos_combo.setCurrentIndex(idx)
        self.gas_eos_combo.setEnabled(bool(enabled) and not self._read_only)
        self.gas_eos_combo.setToolTip("" if enabled else "单液相无独立气相，不能指定气体状态方程")
        self.gas_eos_combo.blockSignals(False)
        unsupported_gas = (bool(enabled) and (self.decisions.get("engine") == "GEMS3K"))
        legacy = info.get("legacy_ambiguous")
        self.gas_migrate_button.setEnabled(bool(legacy) and not self._read_only)
        if legacy:
            rec = info.get("legacy_record") or {}
            gas_text = (
                "旧记录 P/7 命名空间歧义，禁止静默解释："
                + str(rec.get("message") or "") +
                f"；候选 {rec.get('candidates')}；必须显式迁移选择原生 code "
                "P(PRSV)/7(PR78)/I/-")
        else:
            gas_text = (
                f"EOS 生效：{_fmt(info.get('effective'))}；请求：{_fmt(info.get('requested_code'))}；"
                f"禁用原因：{info.get('reason') or '—'}。"
                + ("缺少独立气相 EOS 生成能力/参数；固定 CT 单液相模型必须保持关闭。"
                   if unsupported_gas else
                   "关闭独立气相时气体 EOS 强制禁用，但溶解挥发物仍在液相守恒。"))
        self.gas_note.setText(gas_text)
        self.volatile_label.setText(self._volatile_summary())

    def _volatile_summary(self) -> str:
        sol = self.spec.get("solutions") or {}
        volatile = md.VOLATILE_ELEMENTS
        conserved = []
        for key, rec in sol.items():
            comp = (rec or {}).get("composition") or {}
            present = [e for e in volatile if e in comp and isinstance(comp.get(e), (int, float))]
            if present:
                conserved.append(f"{key}:{','.join(present)}")
        return ("溶解挥发物守恒元素 " + "/".join(volatile) +
                "；" + ("供液包含 " + "；".join(conserved) if conserved
                        else "供液未记录挥发物元素") +
                "。关闭独立气相不会从液相删除这些组分。")

    def _show_preview_basis(self):
        finite = (self.spec.get("gem_ct") or {}).get("table", {}).get("balance_basis")
        initial = finite and self.preview_panel_combo.currentData() == "initial"
        self.preview_stage_combo.setEnabled(not initial)
        self.preview_stage_combo.setToolTip(
            "初始预平衡独立于进液阶段。请选择进液或换液面板后切换阶段。" if initial else "")
        if finite:
            plan = self.spec["gem_ct"]
            from geochemistry.v250.gem_design import initial_water_key
            try:
                key = initial_water_key(plan["model"], plan["waters"])
                if key not in plan["waters"]:
                    raise ValueError("初始水未绑定")
            except (KeyError, ValueError, TypeError):
                self.preview_panel_combo.setItemText(0, "初始水未绑定，请核对配方与初始条件")
                return
            self.preview_panel_combo.setItemText(
                0, f"初始 {key} · {_fmt(self.spec.get('temperature_C'))} °C · 格水与固相")
        else:
            self.preview_panel_combo.setItemText(0, "initial · 完整初态（格水+格固相）")

    def _fill_preview_controls(self) -> None:
        self._show_preview_basis()
        stages = self.spec.get("stages") or []
        self.preview_stage_combo.blockSignals(True)
        self.preview_stage_combo.clear()
        for i, stage in enumerate(stages):
            if not isinstance(stage, dict):
                continue
            fluid = stage.get("fluid")
            temp = stage.get("temperature_C")
            self.preview_stage_combo.addItem(
                f"[{i}] {fluid} · {_fmt(temp)} °C", i)
        self.preview_stage_combo.blockSignals(False)
        self.preview_material_combo.blockSignals(True)
        self.preview_material_combo.clear()
        self.preview_material_combo.addItem("auto · 按格内主导计数", None)
        for material in self.spec.get("materials") or []:
            if not isinstance(material, dict):
                continue
            label = str(material.get("label"))
            self.preview_material_combo.addItem(
                f"{label} · {material.get('name') or ''} · "
                f"{material.get('hydraulic_domain') or ''}", label)
        self.preview_material_combo.blockSignals(False)

    # -------------------------------------------------------- support derived
    def _refresh_derived(self) -> None:
        """Recompute issues/activity/BCC/native and update all derived views."""
        if not self.spec:
            self._clear_derived()
            return
        src = self._effective_source()
        try:
            self.issues = md.check_modeling_issues(self.spec, self.decisions, source=src)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            self.issues = {"ok": False, "issues": [dict(
                kind="incompatible_record", level="error", scope="model",
                message=f"检查失败: {exc}", items=[])], "grouped": {}, "errors": []}
        try:
            self.activity = md.activity_property_report(
                self.spec, self.decisions, src) if src else None
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            self.activity = None
            self.status_label.setText(f"活度与物性报告失败: {exc}")
        try:
            self.bcc = md.bcc_accounting(self.spec) if isinstance(self.spec.get("gem_ct"), dict) else None
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            self.bcc = None
            self.status_label.setText(f"BCC 分账失败: {exc}")
        try:
            self.phase_table = md.phase_table_audit(self.spec)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            self.phase_table = {"ok": False, "readable": False, "issues": [
                dict(kind="incompatible_record", level="error", message=str(exc), items=[])]}
        try:
            self.native_rows = md.native_package_status(self.spec)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            self.native_rows = [dict(key="status", status="unreadable", viewable=False,
                                     readable=False, dispatchable=False,
                                     errors=[str(exc)], issues=[])]
        self._fill_source_info()
        self._fill_dependencies()
        self._fill_issues()
        self._fill_native_table()
        self._fill_activity()
        self._fill_bcc()
        self._update_banner()
        self._fill_workspace_status_line()

    def _clear_derived(self) -> None:
        self.issues = {}
        self.activity = None
        self.bcc = None
        self.phase_table = None
        self.native_rows = []

    def _fill_dependencies(self) -> None:
        reports = md.element_breaks_for_decision(self.spec, self.decisions)
        self.dependency_table.setRowCount(0)
        rows = []
        for report in reports:
            element = report.get("element")
            for feed in report.get("feeds") or []:
                rows.append([element, "供液", f"{feed.get('id')} · {feed.get('name')}",
                             f"含 {element} = {_fmt(feed.get('value_mol_kgw'))} mol/kgw；取消会破坏/中断"])
            for material in report.get("materials") or []:
                affected = ", ".join(
                    f"{a.get('phase')}(库存{_fmt(a.get('class_inventory_mol'))},分数{_fmt(a.get('solid_fraction'))})"
                    for a in material.get("affected_minerals") or [])
                restricted = ", ".join(material.get("restricted_precipitation_phases") or [])
                rows.append([element, "材料",
                             f"{material.get('label')} · {material.get('name')}",
                             f"受影响矿物: {affected or '—'}; 限域沉淀: {restricted or '—'}"])
            for mineral in report.get("minerals") or []:
                rows.append([element, "矿物", mineral.get("name"),
                             f"化学计量 {element}={_fmt(mineral.get('stoichiometry'))}; "
                             f"库存={_fmt(mineral.get('inventory_mol'))}; "
                             f"价态/权限={mineral.get('permission')}; 影响相权限"])
            for group in report.get("groups") or []:
                rows.append([element, "固定分区组", group, "组分中包含该元素"])
            if report.get("species_count"):
                rows.append([element, "水相物种", str(report.get("species_count")),
                             "示例: " + ", ".join(report.get("species_sample") or [])])
        self.dependency_table.setRowCount(len(rows))
        for r, values in enumerate(rows):
            for c, value in enumerate(values):
                self.dependency_table.setItem(r, c, _item(value))
        if reports:
            names = "、".join(str(r.get("element")) for r in reports)
            fcount = sum(len(r.get("feeds") or []) for r in reports)
            mcount = sum(len(r.get("minerals") or []) for r in reports)
            matcount = sum(len(r.get("materials") or []) for r in reports)
            gcount = sum(len(r.get("groups") or []) for r in reports)
            self.dependency_label.setText(
                f"未保留元素 {len(reports)} 个：{names}；精确影响：供液 {fcount}、"
                f"矿物/端元 {mcount}、材料 {matcount}、固定分区组 {gcount}。"
                f"下方逐项列出；检查错误见不兼容/缺失表。")
        else:
            self.dependency_label.setText(
                "当前元素 IC 选择完整：取消任一项会在此精确列出被破坏的供液、矿物和材料。")

    def _fill_issues(self) -> None:
        issues = self.issues or {}
        grouped = issues.get("grouped") or {}
        counts = (f"不兼容记录 {len(grouped.get('incompatible_record') or [])} · "
                  f"重复标准态 {len(grouped.get('duplicate_standard_state') or [])} · "
                  f"缺失物种 {len(grouped.get('missing_species') or [])} · "
                  f"错误 {len(issues.get('errors') or [])}")
        self.issue_summary_label.setText(
            f"检查结果：{'通过' if issues.get('ok') else '存在问题'}；{counts}")
        rows = issues.get("issues") or []
        self.issues_table.setRowCount(len(rows))
        for i, issue in enumerate(rows):
            items = issue.get("items") or []
            values = [issue.get("kind") or "—", issue.get("level") or "—",
                      issue.get("scope") or "—", issue.get("message") or "—",
                      ", ".join(str(x) for x in items[:12]) or "—"]
            for j, value in enumerate(values):
                self.issues_table.setItem(i, j, _item(value))

    def _fill_native_table(self) -> None:
        rows = self.native_rows or []
        self.native_table.setRowCount(len(rows))
        for i, rec in enumerate(rows):
            problems = list(rec.get("errors") or []) + [
                f"{x.get('kind')}:{x.get('message')}" for x in (rec.get("issues") or [])[:5]]
            problems += list(rec.get("dispatch_issues") or [])
            values = [rec.get("key") or "—", rec.get("status") or "—",
                      _fmt(rec.get("viewable")), _fmt(rec.get("readable")),
                      _fmt(rec.get("dispatchable")),
                      "; ".join(str(x) for x in problems[:8]) or "—"]
            for j, value in enumerate(values):
                self.native_table.setItem(i, j, _item(value))

    def _fill_activity(self) -> None:
        act = self.activity
        if not act:
            self.activity_summary_label.setText("当前修订没有可用的活度/物性报告")
            for table in (self.gamma_table, self.water_activity_table,
                          self.liquid_properties_table, self.phase_table_table):
                table.setRowCount(0)
            for label in (self.tp_label, self.gamma_label, self.background_label,
                          self.neutral_label, self.gas_props_label,
                          self.volatiles_props_label, self.phase_table_label):
                label.setText("—")
            return
        aq = act.get("aqueous_model") or {}
        bg = act.get("b_gamma_a0") or {}
        self.activity_summary_label.setText(
            f"活度模型：{aq.get('code')} · {aq.get('name')}（key={aq.get('key')}，"
            f"盐度提示 I≤{aq.get('guidance_max_I')}，native={aq.get('native_model')}）")
        tp = act.get("temperature_pressure") or {}
        self.tp_label.setText(
            f"温压依赖：T={_fmt(tp.get('T_C'))} °C ({_fmt(tp.get('T_K'))} K) · "
            f"P={_fmt(tp.get('P_MPa'))} MPa · 数据库 {tp.get('database')} · "
            f"SHA {tp.get('database_sha256')} · 阶段温度 {_fmt(tp.get('stage_temperatures_C'))}\n"
            f"水导数表 denW/epsW：{_fmt(tp.get('water_derivatives'))} · {tp.get('note')}")
        self.gamma_label.setText(
            f"b_gamma / a0：是否逐物种参数化 = {_fmt(bg.get('parametrised_for_gamma_a0'))}；"
            f"b_gamma={_fmt(bg.get('b_gamma'))}；a0={_fmt(bg.get('a0'))}；"
            f"原生模型={_fmt(bg.get('native_models'))}；{bg.get('note')}")
        gamma_rows = []
        gamma = self._effective_source().get("gamma_parameters") if self._effective_source() else None
        if isinstance(gamma, list):
            for entry in gamma[:200]:
                gamma_rows.append([entry.get("species") or entry.get("name"),
                                   _fmt(entry.get("a0")), _fmt(entry.get("b_gamma")),
                                   f"来源记录 {entry.get('source') or 'PHREEQC'}；"
                                   f"LLNL={entry.get('llnl_gamma') or '—'}"])
        if not gamma_rows:
            gamma_rows.append(["GEMS3K/导出表", _fmt(bg.get("a0")), _fmt(bg.get("b_gamma")),
                               f"native={bg.get('native_models')}; raw_PMc={_fmt(bg.get('raw_PMc'))}; "
                               f"raw_sMod={_fmt(bg.get('raw_sMod'))}"])
        gamma_rows.append(["参数计数", "—", "—", f"记录数 {len(gamma or []) if isinstance(gamma, list) else 0}"])
        self.gamma_table.setRowCount(len(gamma_rows))
        for i, vals in enumerate(gamma_rows):
            for j, val in enumerate(vals):
                self.gamma_table.setItem(i, j, _item(val))
        salt = act.get("background_salt") or {}
        self.background_label.setText(
            f"背景盐：{salt.get('model_background')}；供液 Cl={_fmt(salt.get('feed_chloride_mol_kg'))}；"
            f"供液 Na={_fmt(salt.get('feed_Na_mol_kg'))}；{salt.get('note')}")
        neutral = act.get("neutral_species") or {}
        species = neutral.get("species") or []
        self.neutral_label.setText(
            f"中性组分：{neutral.get('count', len(species))} 个（来源：{neutral.get('source')}）"
            f" · 示例：{', '.join(species[:16])}{' …' if len(species) > 16 else ''}")
        # Water activity table.
        details = act.get("water_details") or {}
        salinity = act.get("applicable_salinity") or {}
        water_rows = []
        for key, info in details.items():
            reason = info.get("reason") or ""
            water_rows.append([
                key, _fmt(info.get("water_activity")), _fmt(info.get("pH")),
                _fmt(info.get("ionic_strength")), _fmt(info.get("density_kg_m3")),
                _fmt(info.get("chloride_mol_kg")), _fmt(info.get("free_water_mol")),
                _fmt(salinity.get("guidance_max_I")),
                (reason or info.get("water_activity_basis") or "—"),
            ])
        for key, value in (act.get("water_activity") or {}).items():
            if not any(r[0] == key for r in water_rows):
                water_rows.append([key, _fmt(value), "—", "—", "—", "—", "—",
                                   _fmt(salinity.get("guidance_max_I")), "summary"])
        self.water_activity_table.setRowCount(len(water_rows))
        for i, vals in enumerate(water_rows):
            for j, val in enumerate(vals):
                self.water_activity_table.setItem(i, j, _item(val))
        self.liquid_properties_table.setRowCount(0)
        lp = act.get("liquid_properties") or {}
        lp_rows = []
        density = lp.get("density") or {}
        for entry in density.get("entries") or []:
            lp_rows.append(["密度", f"{entry.get('key')}: {_fmt(entry.get('value_kg_m3'))} kg/m³",
                            entry.get("source") or "—",
                            "可用=" + _fmt(entry.get("available"))])
        dielectric = lp.get("dielectric") or {}
        lp_rows.append(["介电常数", _fmt(dielectric.get("value")),
                        dielectric.get("source") or "—",
                        f"与密度独立={_fmt(dielectric.get('independent_of_density'))}; "
                        f"与黏度独立={_fmt(dielectric.get('independent_of_viscosity'))}"])
        viscosity = lp.get("viscosity") or {}
        lp_rows.append(["黏度", f"{_fmt(viscosity.get('value_Pa_s'))} Pa·s",
                        viscosity.get("source") or "—",
                        f"代理={_fmt(viscosity.get('proxy'))}; "
                        f"与密度独立={_fmt(viscosity.get('independent_of_solution_density'))}"])
        lp_rows.append(["适用盐度", f"I={_fmt(salinity.get('native_ionic_strength'))}",
                        "native 离子强度", f"提示上限={_fmt(salinity.get('guidance_max_I'))}; "
                        f"范围内={_fmt(salinity.get('within_guidance'))}; {salinity.get('note') or ''}"])
        self.liquid_properties_table.setRowCount(len(lp_rows))
        for i, vals in enumerate(lp_rows):
            for j, val in enumerate(vals):
                self.liquid_properties_table.setItem(i, j, _item(val))
        gas = act.get("gas") or {}
        self.gas_props_label.setText(
            f"气相：存在={_fmt(gas.get('gas_present'))}；EOS 生效={gas.get('eos_code')} "
            f"({(gas.get('eos') or {}).get('name')})；可切换={_fmt(gas.get('eos_selectable'))}；"
            f"声明气相={_fmt(gas.get('declared_gas_phases'))}；"
            f"禁用原因={gas.get('disabled_reason') or '—'}；{gas.get('note') or ''}")
        dv = gas.get("dissolved_volatiles") or {}
        self.volatiles_props_label.setText(
            f"溶解挥发物：守恒={_fmt(dv.get('conserved'))}；元素={_fmt(dv.get('elements'))}；"
            f"物种数={dv.get('species_count')}；示例={_fmt(dv.get('species_sample'))}；"
            f"{dv.get('note') or ''}")
        self._fill_phase_table()

    def _fill_phase_table(self) -> None:
        audit = self.phase_table or {}
        if not audit:
            self.phase_table_label.setText("无导出相表审计")
            self.phase_table_table.setRowCount(0)
            return
        self.phase_table_label.setText(
            f"导出相表：可读取={_fmt(audit.get('readable'))}；ok={_fmt(audit.get('ok'))}；"
            f"组={audit.get('group')}；绑定 SHA={audit.get('binding_sha256')}；"
            f"表 {audit.get('table_database')} SHA={audit.get('table_sha256')}；"
            f"比对物种 {audit.get('table_rows_compared')}/{audit.get('expected_species_count')}；"
            f"问题 {len(audit.get('issues') or [])} 个")
        phases = audit.get("phases") or []
        self.phase_table_table.setRowCount(len(phases))
        for i, phase in enumerate(phases):
            records = phase.get("records") or []
            note = f"记录 {len(records)}"
            if phase.get("kind") == "solution":
                note += f"；示例 {', '.join((phase.get('species') or [])[:6])}"
            vals = [phase.get("index"), phase.get("phase"), phase.get("kind"),
                    phase.get("count") or len(phase.get("species") or []), note]
            for j, val in enumerate(vals):
                self.phase_table_table.setItem(i, j, _item(_fmt(val)))

    def _fill_bcc(self) -> None:
        plan = self.spec.get("gem_ct") or {}
        self.path_label.clear()
        if plan.get("table", {}).get("balance_basis"):
            from geochemistry.v250.gem_conditions import stage_inputs
            try:
                rows = stage_inputs(self.spec)
                route = " → ".join(
                    f"{'初始' if not r['index'] else r['index']} {r['fluid']} "
                    f"{r['temperature_C']:g} °C / {r['pressure_Pa']/1e6:g} MPa" for r in rows)
                stock = plan["initial"]["held_isolated_mol"]
                held = "、".join(f"{k} {v:.4g}" for k,v in stock.items() if v)
                self.path_label.setText(f"规定温度 · 参考绝压　{route}\n"
                    f"原岩干重 {plan['initial']['dry_kg']:.5g} kg　隔离 mol　{held or '无'}")
            except (ValueError,KeyError,TypeError) as exc:
                self.path_label.setText(f"请在流体阶段页修复输入　{exc}")
        bcc = self.bcc
        if not bcc:
            self.bcc_summary_label.setText("当前修订没有 GEMS3K CT 分账数据")
            self.bcc_closure_label.setText("—")
            for table in (self.bcc_water_table, self.bcc_solid_table,
                          self.bcc_material_table, self.bcc_group_table):
                table.setRowCount(0)
            return
        closure = bcc.get("closure") or {}
        water = bcc.get("water") or []
        solid = bcc.get("solid") or []
        mats = bcc.get("spatial_materials") or []
        groups = bcc.get("spatial_groups") or []
        self.bcc_summary_label.setText(
            f"BCC 分账：水 {len(water)} 供液 · 固体/端元 {len(solid)} 相 · "
            f"材料 {len(mats)} 区 · 固定分区组 {len(groups)} 个。"
            f" 库存闭合={_fmt(closure.get('class_inventory_closed'))} "
            f"(maxΔ={_fmt(closure.get('class_inventory_max_delta_mol'))} mol)；"
            f"初始摘要核对={_fmt(closure.get('initial_summary_verified'))}；"
            f"气相关闭={_fmt(closure.get('gas_disabled'))}")
        self.bcc_closure_label.setText(
            f"孔容闭合：mobile+film={_fmt(closure.get('mobile_plus_film_m3'))} m³，"
            f"pore={_fmt(closure.get('pore_m3'))} m³，相等={_fmt(closure.get('pore_matches_sum'))}；"
            f"mobile={_fmt(closure.get('mobile_m3'))}，film={_fmt(closure.get('film_m3'))}；"
            f"original/projected={_fmt(closure.get('original_pore_m3'))}/"
            f"{_fmt(closure.get('projected_pore_m3'))}，保留比例={_fmt(closure.get('retained_fraction'))}，"
            f"膜格={closure.get('film_cells')}；隔离/固定非零={_fmt(closure.get('held_isolated_nonzero'))}；"
            f"可达省略非零={_fmt(closure.get('omitted_accessible_nonzero'))}；"
            f"初始摘要={closure.get('initial_summary_path')} "
            f"SHA={closure.get('initial_summary_sha256')} {closure.get('initial_summary_reason') or ''}")
        rows = []
        for w in water:
            rows.append([
                w.get("key"), w.get("source"), _fmt(w.get("inventory_sum_mol_kgw")),
                _fmt(w.get("chloride_mol_kg")), _fmt(w.get("water_activity")),
                _fmt(w.get("pH")), _fmt(w.get("ionic_strength")),
                f"bIC={_fmt(w.get('native_bIC'))}; rMB={_fmt(w.get('native_max_rMB'))}; "
                f"native可用={_fmt(w.get('native_available'))}",
                w.get("native_reason") or w.get("unit") or "—",
            ])
        self.bcc_water_table.setRowCount(len(rows))
        for i, vals in enumerate(rows):
            for j, val in enumerate(vals):
                self.bcc_water_table.setItem(i, j, _item(val))
        rows = []
        for s in solid:
            rows.append([
                s.get("mineral"), _fmt(s.get("inventory_mol")),
                _fmt(s.get("class_sum_mol")), _fmt(s.get("closure_delta_mol")),
                _fmt(s.get("molar_volume_m3_mol")), _fmt(s.get("atoms")),
                f"{s.get('permission')}; 表内={_fmt(s.get('in_table'))}",
            ])
        self.bcc_solid_table.setRowCount(len(rows))
        for i, vals in enumerate(rows):
            for j, val in enumerate(vals):
                self.bcc_solid_table.setItem(i, j, _item(val))
        rows = []
        for m in mats:
            rows.append([
                m.get("label"), m.get("name"), m.get("material_kind"),
                m.get("hydraulic_domain"), _fmt(m.get("accessible")),
                _fmt(m.get("class_inventory_sum_mol")),
                ", ".join(m.get("allowed_dissolve_phases") or []) or "—",
                f"位点沉淀={', '.join(m.get('precipitation_site_phases') or []) or '—'}; "
                f"孔容反馈={', '.join(m.get('volume_feedback_phases') or []) or '—'}; "
                f"限域={', '.join(m.get('restricted_precipitation_phases') or []) or '—'}",
            ])
        self.bcc_material_table.setRowCount(len(rows))
        for i, vals in enumerate(rows):
            for j, val in enumerate(vals):
                self.bcc_material_table.setItem(i, j, _item(val))
        rows = []
        for g in groups:
            rows.append([
                g.get("group"), _fmt(len(g.get("components") or [])),
                ", ".join(g.get("permitted_phases") or []) or "—",
                g.get("species_count"), g.get("system_sha256"), g.get("binding_entry"),
            ])
        self.bcc_group_table.setRowCount(len(rows))
        for i, vals in enumerate(rows):
            for j, val in enumerate(vals):
                self.bcc_group_table.setItem(i, j, _item(val))

    def _update_banner(self) -> None:
        if not self.spec:
            self.banner_label.setText("等待载入模型修订")
            return
        engine = self.decisions.get("engine") or "—"
        source = self.decisions.get("data_source_id") or "—"
        inv = bool(self.decisions.get("invalidated_native"))
        issues = self.issues or {}
        am = self.decisions.get("aqueous_model") or {}
        eff = am.get("effective") or {}
        aq_txt = (f"请求 {am.get('code')}/{am.get('name')} · 实际 {eff.get('code')}/"
                  f"{eff.get('name')} (sMod {eff.get('raw_sMod')}, {eff.get('background')})"
                  if eff else f"水相 {am.get('code')}/{am.get('name')}（无有效原生包）")
        self.banner_label.setText(
            f"引擎 {engine} → 数据源 {source} → "
            f"子库 {len(self.decisions.get('sublibraries') or [])} / 相类 "
            f"{len(self.decisions.get('phase_classes') or [])} / 元素 "
            f"{len(self.decisions.get('elements') or [])} / DC "
            f"{len(self.decisions.get('aqueous_dc') or [])} / 端元 "
            f"{len(self.decisions.get('endmembers') or [])} / {aq_txt} / 气相 "
            f"{'开' if (self.decisions.get('gas') or {}).get('enabled') else '关'}"
            f" · 检查{'通过' if issues.get('ok') else '有问题'}"
            f"{' · 可派发' if issues.get('dispatchable') else ' · 阻止生成/提交'}"
            f"{' · 原生包已失效' if inv else ''}")
        if am.get("conflict") and am.get("revision_entry"):
            self.banner_label.setText(self.banner_label.text() +
                                      " · 冲突需新建修订（不改旧修订）")

    # ----------------------------------------------------------- ui handlers
    def _filter_table(self, table: QTableWidget, text: str, column: int = 0) -> None:
        needle = str(text or "").strip().lower()
        for row in range(table.rowCount()):
            item = table.item(row, column)
            hay = (item.text() if item else "").lower()
            if not hay and table.columnCount() > 1:
                # include all cells for filtering species
                hay = " ".join(
                    (table.item(row, c).text().lower() if table.item(row, c) else "")
                    for c in range(table.columnCount()))
            table.setRowHidden(row, bool(needle) and needle not in hay)

    def _filter_elements(self, *_):
        self._filter_table(self.element_table, self.element_filter.text(), 0)

    def _filter_dc(self, *_):
        self._filter_table(self.dc_table, self.dc_filter.text(), 1)

    def _filter_endmembers(self, *_):
        self._filter_table(self.endmember_table, self.endmember_filter.text(), 1)

    def _commit(self, draft: dict, text: str, *, refresh: bool = True) -> dict:
        """Apply a panel-side decision change and emit it to the host editor."""
        self.clear_preview()
        self.spec = draft
        self.decisions = draft.get("modeling_decisions") or md.default_decisions(draft)
        if refresh:
            self._loading = True
            try:
                self._table_rows_cache = None
                self._refresh_derived()
            finally:
                self._loading = False
        self.status_label.setText(text)
        self.statusChanged.emit(text)
        self.draftRequested.emit(copy.deepcopy(draft), text)
        return draft

    def _draft_with_decisions(self, decisions: dict, *, spec: dict | None = None) -> dict:
        draft = copy.deepcopy(spec if spec is not None else self.spec)
        draft["modeling_decisions"] = copy.deepcopy(decisions)
        return draft

    def change_data_source(self, source_id: str) -> dict:
        if not self.spec:
            return {"ok": False, "error": "尚未载入修订"}
        if self._read_only:
            return {"ok": False, "error": "只读修订：不允许修改数据源"}
        try:
            draft, info = md.set_data_source(self.spec, source_id, self.decisions)
        except (ValueError, KeyError, TypeError) as exc:
            return {"ok": False, "error": str(exc)}
        if info.get("changed"):
            msg = (f"切换数据源 {info.get('from')} → {info.get('to')}："
                   f"原生包已失效（{info.get('invalidated', {}).get('reason')}），"
                   f"失效绑定 {len(info.get('invalidated', {}).get('invalidated') or [])} 个")
        else:
            msg = f"数据源保持 {source_id}（无变化）"
        self._loading = True
        try:
            self._table_rows_cache = None
            self._refresh_for_source_switch(draft, msg)
        finally:
            self._loading = False
        return {"ok": True, "info": info, "draft": draft}

    def _refresh_for_source_switch(self, draft: dict, msg: str) -> None:
        # Rebuild source-bound widgets and preview controls before committing.
        old_spec = self.spec
        self.clear_preview()
        self.spec = draft
        self.decisions = draft.get("modeling_decisions") or md.default_decisions(draft)
        sid = self.decisions.get("data_source_id")
        self.source = self._source_by_id(sid)
        self.sources = md.list_data_sources(self.spec)
        self.source = self._source_by_id(sid) or self.source
        self._fill_engine_and_sources()
        self._fill_selection_lists()
        self._fill_elements()
        self._fill_dc_endmembers()
        self._fill_models_and_gas()
        self._fill_preview_controls()
        self._refresh_derived()
        self.status_label.setText(msg)
        self.statusChanged.emit(msg)
        self.draftRequested.emit(copy.deepcopy(draft), msg)

    def change_aqueous_model(self, code: str) -> dict:
        if not self.spec:
            return {"ok": False, "error": "尚未载入修订"}
        if self._read_only:
            return {"ok": False, "error": "只读修订：不允许修改水相模型"}
        try:
            draft, info = md.set_aqueous_model(self.spec, code, self.decisions)
        except (ValueError, KeyError, TypeError) as exc:
            return {"ok": False, "error": str(exc)}
        if info.get("changed"):
            msg = (f"切换水相活度模型 {info.get('from')} → {info.get('to')}："
                   f"原生包已失效")
            if not info.get("supported"):
                msg += "；" + str(info.get("reason") or "缺少生成能力/参数，已阻止生成和提交")
        else:
            msg = f"水相活度模型保持 {info.get('aqueous_model', {}).get('code')}（无变化）"
        self._loading = True
        try:
            self.spec = draft
            self.decisions = draft.get("modeling_decisions") or md.default_decisions(draft)
            self._fill_models_and_gas()
            self._commit(draft, msg)
        finally:
            self._loading = False
        return {"ok": True, "info": info, "draft": draft,
                "supported": info.get("supported", True), "reason": info.get("reason")}

    def change_aqueous_parameters(self, params=None, *, code: str | None = None,
                                  background: str | None = None,
                                  mode: str | None = None) -> dict:
        if not self.spec:
            return {"ok": False, "error": "尚未载入修订"}
        if self._read_only:
            return {"ok": False, "error": "只读修订：不允许修改水相参数"}
        try:
            draft, info = md.set_aqueous_parameters(
                self.spec, params, code=code, background=background,
                mode=mode, decisions=self.decisions)
        except (ValueError, KeyError, TypeError) as exc:
            return {"ok": False, "error": str(exc)}
        msg = ("水相模型参数已更新" if info.get("changed") else
               "水相模型参数无变化")
        if info.get("changed"):
            msg += f"；旧原生包已失效，请求 {info.get('to')} {info.get('params')} " \
                   f"背景 {info.get('background')}"
        self._loading = True
        try:
            self.spec = draft
            self.decisions = draft.get("modeling_decisions") or md.default_decisions(draft)
            self._fill_models_and_gas()
            self._commit(draft, msg)
        finally:
            self._loading = False
        return {"ok": True, "info": info, "draft": draft,
                "supported": info.get("supported", False),
                "reason": info.get("reason")}

    def _on_apply_aqueous_params(self):
        if self._loading or self._read_only or not self.spec:
            return
        text = self.aqueous_params_edit.text().strip()
        try:
            params = json.loads(text) if text else None
            result = self.change_aqueous_parameters(
                params, background=self.aqueous_background_edit.text().strip() or None)
        except (ValueError, TypeError) as exc:
            result = {"ok": False, "error": str(exc)}
        if not result.get("ok"):
            self.status_label.setText("水相参数未应用: " + str(result.get("error")))

    def gas_migration_preview(self, target_code: str,
                              interpretation: str | None = None) -> dict:
        if not self.spec:
            return {"ok": False, "error": "尚未载入修订"}
        try:
            preview = md.migrate_gas_eos(self.decisions, target_code,
                                         interpretation=interpretation)
        except (ValueError, KeyError, TypeError) as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "preview": preview}

    def apply_gas_migration(self, target_code: str,
                            interpretation: str | None = None) -> dict:
        if not self.spec:
            return {"ok": False, "error": "尚未载入修订"}
        if self._read_only:
            return {"ok": False, "error": "只读修订：不允许迁移气相配置"}
        result = self.gas_migration_preview(target_code, interpretation)
        if not result.get("ok"):
            return result
        preview = result["preview"]
        decisions = copy.deepcopy(self.decisions)
        decisions["gas"] = copy.deepcopy(preview["migrated_gas"])
        spec = copy.deepcopy(self.spec)
        gcfg = dict(spec.get("gas") or {})
        gcfg["enabled"] = bool(decisions["gas"].get("enabled"))
        gcfg["eos"] = decisions["gas"].get("eos")
        gcfg["eos_contract_version"] = md.GAS_EOS_SCHEMA
        gcfg["legacy_migration"] = copy.deepcopy(decisions["gas"].get("legacy_migration"))
        spec["gas"] = gcfg
        draft = self._draft_with_decisions(decisions, spec=spec)
        msg = (f"已将旧 P/7 气相记录显式迁移为 {preview['chosen_target']['code']} "
               f"({preview['chosen_target']['descriptor'].get('name')})；原记录保留在 legacy_migration")
        self._loading = True
        try:
            self.spec = draft
            self.decisions = decisions
            self._fill_models_and_gas()
            self._commit(draft, msg, refresh=True)
        finally:
            self._loading = False
        return {"ok": True, "preview": preview, "draft": draft}

    def _on_gas_migrate_clicked(self):
        if self._loading or self._read_only or not self.spec:
            return
        code, ok = QInputDialog.getItem(
            self, "显式迁移旧 P/7 气相记录",
            "请选择目标原生 code（P=PRSV，7=PR78，I=理想，-=关闭）：",
            ["P", "7", "I", "-"], 0, False)
        if ok:
            result = self.apply_gas_migration(code)
            if not result.get("ok"):
                self.status_label.setText("气相迁移未应用: " + str(result.get("error")))

    def set_gas_config(self, enabled: bool, eos: str | None = None) -> dict:
        if not self.spec:
            return {"ok": False, "error": "尚未载入修订"}
        if self._read_only:
            return {"ok": False, "error": "只读修订：不允许修改气相配置"}
        enabled = bool(enabled)
        gas = (self.decisions or {}).get("gas") or {}
        previous_eos = gas.get("eos")
        requested = (eos if eos is not None else
                     (previous_eos if previous_eos not in (None, "", "-") else
                      ("I" if enabled else None)))
        try:
            decisions = md.set_gas_config(self.decisions, enabled, requested)
        except (ValueError, KeyError, TypeError) as exc:
            self.gas_presence_check.blockSignals(True)
            self.gas_presence_check.setChecked(bool(gas.get("enabled")))
            self.gas_presence_check.blockSignals(False)
            return {"ok": False, "error": str(exc)}
        gas = decisions["gas"]
        info = md.gas_eos_available_for(enabled, gas.get("eos"),
                                        record=(gas if enabled else None))
        desc = info.get("effective") or {"code": gas.get("eos"), "name": "legacy_ambiguous"}
        spec = copy.deepcopy(self.spec)
        gcfg = dict(spec.get("gas") or {})
        gcfg["enabled"] = enabled
        gcfg["eos"] = gas.get("eos")
        gcfg["eos_contract_version"] = md.GAS_EOS_SCHEMA
        if enabled:
            gcfg.setdefault("partial_pressure_Pa", {})
            gcfg.setdefault("components", [])
        spec["gas"] = gcfg
        draft = self._draft_with_decisions(decisions, spec=spec)
        msg = (f"独立气相：{'开启' if enabled else '关闭'}；"
               f"EOS 生效 {desc.get('code')}（{desc.get('name')}），"
               f"禁用原因 {info.get('reason') or '—'}")
        if enabled and decisions.get("engine") == "GEMS3K":
            msg += "；缺少独立气相 EOS 生成能力/参数，已停止新输入生成和提交"
        self._loading = True
        try:
            self.spec = draft
            self.decisions = decisions
            self._fill_models_and_gas()
            self._fill_preview_controls()
            self._commit(draft, msg, refresh=True)
        finally:
            self._loading = False
        return {"ok": True, "gas": gas, "draft": draft, "info": info}

    def toggle_element(self, element: str, selected: bool) -> dict:
        if not self.spec:
            return {"ok": False, "error": "尚未载入修订"}
        if self._read_only:
            return {"ok": False, "error": "只读修订：不允许修改元素选择"}
        selected_set = set(self.decisions.get("elements") or [])
        if selected:
            selected_set.add(element)
        else:
            selected_set.discard(element)
        new_list = [e for e in (self.decisions.get("elements_available") or [])
                    if e in selected_set] + [
            e for e in selected_set if e not in (self.decisions.get("elements_available") or [])]
        try:
            draft, info = md.set_selection(self.spec, "elements", new_list, decisions=self.decisions)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        msg = f"{'保留' if selected else '取消'}元素 {element}"
        if info.get("changed"):
            msg += "；原原生包已失效，须按新选择重建读回"
        self._loading = True
        try:
            # Simpler targeted refresh: fill elements checkbox then derived views.
            self._fill_elements_check_state(selected_set)
            self._commit(draft, msg, refresh=True)
        finally:
            self._loading = False
        return {"ok": True, "draft": draft}

    def _fill_elements_check_state(self, selected_set: set[str]) -> None:
        self.element_table.blockSignals(True)
        for row in range(self.element_table.rowCount()):
            el_item = self.element_table.item(row, 0)
            check = self.element_table.item(row, 1)
            if el_item and check:
                check.setCheckState(
                    Qt.Checked if el_item.text() in selected_set else Qt.Unchecked)
        self.element_table.blockSignals(False)

    def toggle_dc(self, species: str, selected: bool) -> dict:
        if self._read_only:
            return {"ok": False, "error": "只读修订：不允许修改水相 DC"}
        selected_set = set(self.decisions.get("aqueous_dc") or [])
        if selected:
            selected_set.add(species)
        else:
            selected_set.discard(species)
        available = list(self.decisions.get("aqueous_dc_available") or [])
        new_list = [x for x in available if x in selected_set] + [
            x for x in sorted(selected_set) if x not in available]
        try:
            draft, info = md.set_selection(self.spec, "aqueous_dc", new_list, decisions=self.decisions)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        msg = f"{'保留' if selected else '取消'}水相 DC {species}"
        if info.get("changed"):
            msg += "；原原生包已失效，须按新选择重建读回"
        self._loading = True
        try:
            self.dc_table.blockSignals(True)
            for row in range(self.dc_table.rowCount()):
                if self.dc_table.item(row, 1) and self.dc_table.item(row, 1).text() == species:
                    self.dc_table.item(row, 0).setCheckState(
                        Qt.Checked if selected else Qt.Unchecked)
            self.dc_table.blockSignals(False)
            self._commit(draft, msg)
        finally:
            self._loading = False
        return {"ok": True, "draft": draft}

    def toggle_endmember(self, mineral: str, selected: bool) -> dict:
        if self._read_only:
            return {"ok": False, "error": "只读修订：不允许修改端元选择"}
        selected_set = set(self.decisions.get("endmembers") or [])
        if selected:
            selected_set.add(mineral)
        else:
            selected_set.discard(mineral)
        available = list(self.decisions.get("endmembers_available") or [])
        new_list = [x for x in available if x in selected_set] + [
            x for x in sorted(selected_set) if x not in available]
        try:
            draft, info = md.set_selection(self.spec, "endmembers", new_list, decisions=self.decisions)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        msg = f"{'保留' if selected else '取消'}端元 {mineral}"
        if info.get("changed"):
            msg += "；原原生包已失效，须按新选择重建读回"
        self._loading = True
        try:
            self.endmember_table.blockSignals(True)
            for row in range(self.endmember_table.rowCount()):
                if self.endmember_table.item(row, 1) and self.endmember_table.item(row, 1).text() == mineral:
                    self.endmember_table.item(row, 0).setCheckState(
                        Qt.Checked if selected else Qt.Unchecked)
            self.endmember_table.blockSignals(False)
            self._commit(draft, msg)
        finally:
            self._loading = False
        return {"ok": True, "draft": draft}

    def toggle_sublibrary(self, sublibrary: str, selected: bool) -> dict:
        if self._read_only:
            return {"ok": False, "error": "只读修订：不允许修改子库选择"}
        chosen = set(self.decisions.get("sublibraries") or [])
        if selected:
            chosen.add(sublibrary)
        else:
            chosen.discard(sublibrary)
        available = list(self.decisions.get("sublibraries_available") or self.decisions.get("sublibraries") or [])
        new_list = [x for x in available if x in chosen] + [
            x for x in sorted(chosen) if x not in available]
        try:
            draft, info = md.set_selection(self.spec, "sublibraries", new_list, decisions=self.decisions)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        self._loading = True
        try:
            self._fill_selection_lists()
            self._commit(draft, f"子库{'保留' if selected else '取消'}: {sublibrary}")
        finally:
            self._loading = False
        return {"ok": True, "draft": draft}

    def toggle_phase_class(self, phase_class: str, selected: bool) -> dict:
        if self._read_only:
            return {"ok": False, "error": "只读修订：不允许修改相类选择"}
        chosen = set(self.decisions.get("phase_classes") or [])
        if selected:
            chosen.add(phase_class)
        else:
            chosen.discard(phase_class)
        available = list(self.decisions.get("phase_classes_available") or self.decisions.get("phase_classes") or [])
        new_list = [x for x in available if x in chosen] + [
            x for x in sorted(chosen) if x not in available]
        try:
            draft, info = md.set_selection(self.spec, "phase_classes", new_list, decisions=self.decisions)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        self._loading = True
        try:
            self._fill_selection_lists()
            self._commit(draft, f"相类{'保留' if selected else '取消'}: {phase_class}")
        finally:
            self._loading = False
        return {"ok": True, "draft": draft}

    # UI signals -----------------------------------------------------------
    def _on_engine_combo(self, engine: str) -> None:
        if self._loading:
            return
        self.engineRequested.emit(engine)

    def _on_source_combo(self, *_):
        if self._loading:
            return
        sid = self.source_combo.currentData()
        if sid:
            self.change_data_source(str(sid))

    def _on_sublibrary_changed(self, item) -> None:
        if self._loading:
            return
        self.toggle_sublibrary(str(item.data(Qt.UserRole)),
                               item.checkState() == Qt.Checked)

    def _on_phase_class_changed(self, item) -> None:
        if self._loading:
            return
        self.toggle_phase_class(str(item.data(Qt.UserRole)),
                                item.checkState() == Qt.Checked)

    def _on_element_changed(self, item) -> None:
        if self._loading or item.column() != 1:
            return
        el_item = self.element_table.item(item.row(), 0)
        if not el_item:
            return
        self.toggle_element(el_item.text(), item.checkState() == Qt.Checked)

    def _on_dc_changed(self, item) -> None:
        if self._loading or item.column() != 0:
            return
        species = self.dc_table.item(item.row(), 1)
        if species:
            self.toggle_dc(species.text(), item.checkState() == Qt.Checked)

    def _on_endmember_changed(self, item) -> None:
        if self._loading or item.column() != 0:
            return
        mineral = self.endmember_table.item(item.row(), 1)
        if mineral:
            self.toggle_endmember(mineral.text(), item.checkState() == Qt.Checked)

    def _on_aqueous_combo(self, *_):
        if self._loading:
            return
        code = self.aqueous_model_combo.currentData()
        if code:
            self.change_aqueous_model(str(code))

    def _on_gas_presence_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self.set_gas_config(bool(checked))

    def _on_gas_eos_combo(self, *_):
        if self._loading:
            return
        code = self.gas_eos_combo.currentData()
        gas = self.decisions.get("gas") or {}
        if code:
            self.set_gas_config(bool(gas.get("enabled")), str(code))

    def _on_run_check_clicked(self) -> None:
        result = self.run_check()
        self.status_label.setText(
            f"检查完成：{'通过' if result.get('ok') else '存在问题'}，"
            f"问题 {len(result.get('issues') or [])} 个")

    def run_check(self) -> dict:
        if not self.spec:
            return {"ok": False, "issues": [], "errors": ["尚未载入修订"]}
        self._loading = True
        try:
            self.issues = md.check_modeling_issues(
                self.spec, self.decisions, source=self._effective_source())
            try:
                self.native_rows = md.native_package_status(self.spec)
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
                self.native_rows = [dict(key="status", status="unreadable", viewable=False,
                                         readable=False, dispatchable=False,
                                         errors=[str(exc)], issues=[])]
            self._fill_source_info()
            self._fill_dependencies()
            self._fill_issues()
            self._fill_native_table()
            self._update_banner()
        finally:
            self._loading = False
        return self.issues

    def _choose_external_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择外部原生包 salts.lst", "",
                                              "GEMS3K 清单 (salts.lst *.lst);;所有文件 (*)")
        if path:
            self.external_path_edit.setText(path)
            self.read_external_package(path)

    def _on_read_external_clicked(self) -> None:
        path = self.external_path_edit.text().strip()
        if path:
            self.read_external_package(path)

    def read_external_package(self, path, key: str | None = None) -> dict:
        if not self.spec:
            return {"ok": False, "error": "尚未载入修订"}
        if self._read_only:
            return {"ok": False, "error": "只读修订：不允许附加外部原生包"}
        result = md.register_external_native(
            self.spec, str(path), source="external package", key=key)
        readback = result.get("readback") or {}
        status = result.get("status") or ("unreadable" if not result.get("ok") else "")
        self.external_status_label.setText(
            f"外部原生包回读：状态={status}；可查看={_fmt(result.get('viewable'))}；"
            f"可读取={_fmt(result.get('readable'))}；可派发={_fmt(result.get('dispatchable'))}；"
            f"错误={_fmt(result.get('error') or readback.get('errors'))}；"
            f"问题={_fmt(readback.get('issues') or readback.get('dispatch_issues'))}")
        if result.get("ok") and result.get("draft"):
            draft = result["draft"]
            draft.setdefault("modeling_decisions", copy.deepcopy(self.decisions))
            msg = (f"外部原生包已回读并附加：{result.get('key')} "
                   f"({status})")
            self._commit(draft, msg)
        else:
            self.status_label.setText(
                f"外部原生包不可读取/派发，未附加：{result.get('error') or readback.get('errors')}")
        return result

    # --- preview ----------------------------------------------------------
    def clear_preview(self, *_):
        self.preview_result = None
        self.preview_summary_label.setText("尚未运行当前输入的单格预览")
        if hasattr(self, "preview_location_label"):
            self.preview_location_label.setText("失败定位：尚未运行单格预览（当前输入已改动，旧预览已清空）")
        for label in (self.preview_equivalence_label, self.preview_amounts_label,
                      self.preview_mass_label, self.preview_volume_label,
                      self.preview_constraints_label, self.preview_missing_label):
            label.setText("—")
        for view in (self.preview_saturation_table, self.preview_ic_table,
                     self.preview_dc_table, self.preview_residuals_table):
            view.setRowCount(0)

    def _on_preview_clicked(self) -> None:
        self.run_preview()

    def run_preview(self, *, stage=None, domain=None, material_label=None,
                    cell_id=None, panel=None) -> dict:
        if not self.spec:
            result = {"ok": False, "errors": ["尚未载入修订"], "writes_formal_a0": False,
                      "writes_files": False}
            self._render_preview(result)
            return result
        if stage is None:
            stage = self.preview_stage_combo.currentData()
            if stage is None:
                stage = 0
        if domain is None:
            domain = self.preview_domain_combo.currentData() or "mobile"
        if material_label is None:
            material_label = self.preview_material_combo.currentData()
            # None means auto: use the actual dominant class of the grid cell.
        if cell_id is None:
            cell_id = int(self.preview_cell_spin.value())
        if panel is None:
            panel = self.preview_panel_combo.currentData() or "initial"
        spec = self.spec
        try:
            spec = self.preview_input() if self.preview_input else self.spec
            result = md.preview_cell(
                spec, stage, str(domain),
                None if material_label is None else str(material_label), int(cell_id),
                decisions=self.decisions, panel=str(panel))
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            message = str(exc)
            owner = getattr(self.preview_input, "__self__", None)
            draft = getattr(owner, "_preview_draft", None)
            if isinstance(draft, dict):
                spec = draft
            location = ("material_layout" if any(tok in message for tok in (
                "端元或权限", "分区权限", "分区物性", "物性变化")) else "modeling_decisions")
            detail_message = message
            input_fields = None
            group = None
            stage_index = None
            fluid = None
            if "建模决策校验未通过，已阻止生成/提交" in message and isinstance(spec, dict):
                try:
                    checked = md.check_modeling_issues(spec, decisions=self.decisions)
                    if not checked.get("ok") or not checked.get("dispatchable"):
                        details = md.modeling_failure_details(spec, checked, stage)
                        location = details["location"]
                        detail_message = details["message"]
                        input_fields = details["input_fields"]
                        group = details["group"]
                        stage_index = details["stage_index"]
                        fluid = details["fluid"]
                except Exception:
                    pass
            guide = md.preview_failure_guide(location)
            sample = None
            if isinstance(spec, dict):
                sample = spec.get("sample") or ((spec.get("gem_ct") or {}).get(
                    "model") or {}).get("sample")
            result = {"ok": False, "errors": [detail_message], "writes_formal_a0": False,
                      "writes_files": False, "stage": stage, "domain": domain,
                      "sample": sample,
                      "material_label": (None if material_label is None else str(material_label)),
                      "cell_id": cell_id, "panel": panel,
                      "failure_location": dict(
                          location=location, panel=panel, domain=domain,
                          cell_id=cell_id, stage=stage, sample=sample,
                          stage_index=stage_index, fluid=fluid, group=group,
                          material_label=(None if material_label is None else str(material_label)),
                          message=detail_message, **guide)}
            if input_fields is not None:
                result["failure_location"]["input_fields"] = input_fields
        self.preview_result = result
        self._render_preview(result)
        return result

    def _render_preview(self, result: dict) -> None:
        ok = bool(result.get("ok"))
        sample = result.get("sample") or (self.spec or {}).get("sample") or (
            (((self.spec or {}).get("gem_ct") or {}).get("model") or {}).get("sample"))
        basis = result.get("resolved_stage")
        if basis:
            title = "初始水" if not basis["index"] else f"阶段 {basis['index']} 进液"
            route = f"{title} {basis['fluid']}"
        else:
            route = (f"阶段 {_fmt(result.get('stage'))} "
                     f"(索引 {_fmt(result.get('stage_index'))}，供液 {_fmt(result.get('fluid_key'))})")
        self.preview_summary_label.setText(
            f"样品 {_fmt(sample)} · 预览{'通过' if ok else '未通过'} · {route} · "
            f"域 {result.get('domain')} · 材料 {result.get('material_label')} "
            f"({result.get('material_name') or '—'}) · cell {result.get('cell_id')} · "
            f"分区组 {result.get('group') or '—'} · 状态码 {_fmt(result.get('status_code'))} · "
            f"T={_fmt(result.get('temperature_C'))} °C · P={_fmt(result.get('pressure_Pa'))} Pa · "
            f"pH={_fmt(result.get('pH'))} · I={_fmt(result.get('ionic_strength'))} · "
            f"rMB={_fmt(result.get('residual_max_rMB'))} · "
            f"写正式A0={_fmt(result.get('writes_formal_a0'))} · 写文件={_fmt(result.get('writes_files'))}")
        if result.get("redox"):
            rx = result["redox"]
            self.preview_summary_label.setText(
                self.preview_summary_label.text() + f" · pe={_fmt(rx['pe'])}"
                f" · Eh={_fmt(rx['Eh_V'])} V · log₁₀(fO₂/bar)={_fmt(rx['log10_fO2_bar'])}"
                f" · 还原当量残差={_fmt(rx['residual_eq_mol'])} mol")
        if result.get("errors"):
            self.preview_summary_label.setText(
                self.preview_summary_label.text() + " · 错误: " + "; ".join(result["errors"]))
        if result.get("warnings"):
            self.preview_summary_label.setText(
                self.preview_summary_label.text() + " · " + " · ".join(result["warnings"]))
        volume = result.get("volume_constraint") or {}
        if "fits_available_volume" in volume:
            status = "满足" if volume["fits_available_volume"] else "超限，需约束求解"
            self.preview_summary_label.setText(
                self.preview_summary_label.text() + f" · 单格孔容 {status}")
        eq = result.get("formal_contact_equivalence") or {}
        if eq:
            self.preview_equivalence_label.setText(
                f"正式等价：几何={_fmt(eq.get('uses_formal_geometry'))} 布局={_fmt(eq.get('uses_formal_layout'))} "
                f"共享库容={_fmt(eq.get('uses_formal_shared_body_capacity'))} 分组={_fmt(eq.get('uses_formal_groups'))} "
                f"support/膜={_fmt(eq.get('uses_formal_support_film_support'))} "
                f"进液独立包={_fmt(eq.get('uses_feed_solution_package'))} 审计试算={_fmt(eq.get('uses_audit_trial'))} "
                f"零轴下限={_fmt(eq.get('zero_axis_floor'))}；{eq.get('note') or ''}")
        else:
            self.preview_equivalence_label.setText(
                "正式等价：材料尺度配方试算（非真实格，不参与正式接触构造）")
        amounts = result.get("amounts") or {}
        self.preview_amounts_label.setText(
            f"预览类型={result.get('preview_kind') or 'material_recipe'} 面板={result.get('panel') or '—'}；"
            f"水源={_fmt((result.get('water_source') or {}).get('kind'))}；"
            f"固源={_fmt((result.get('stock_source') or {}).get('kind'))}；"
            f"摩尔量（归一化 {result.get('normalization') or amounts.get('normalization') or '—'}）："
            f"cell 水 kg={_fmt(result.get('free_water_kg'))}；"
            f"水={_fmt(amounts.get('water_mol', amounts.get('water_mol_kgw')))}；"
            f"水相 DC 和={_fmt(amounts.get('aqueous_dc_sum_mol', amounts.get('aqueous_dc_sum_mol_kgw')))}；"
            f"固相 DC 和={_fmt(amounts.get('solid_dc_sum_mol', amounts.get('solid_dc_sum_mol_kgw')))}；"
            f"总 DC 和={_fmt(amounts.get('total_dc_sum_mol', amounts.get('total_dc_sum_mol_kgw')))}；"
            f"组分和={_fmt(amounts.get('aqueous_component_sums', amounts.get('aqueous_component_sums_mol_kgw')))}")
        mass = result.get("mass_kg") or result.get("mass_kg_per_kg_water") or {}
        self.preview_mass_label.setText(
            f"质量 kg（每 kg 水）：水相={_fmt(mass.get('aqueous'))}，固相={_fmt(mass.get('solid'))}，"
            f"合计={_fmt(mass.get('total'))}；extensive={_fmt(result.get('mass_kg_extensive'))}")
        vol = result.get("volume_m3") or result.get("volume_m3_per_kg_water") or {}
        self.preview_volume_label.setText(
            f"体积 m³（每 kg 水）：水相={_fmt(vol.get('aqueous'))}，固相={_fmt(vol.get('solid'))}，"
            f"合计={_fmt(vol.get('total'))}；extensive={_fmt(result.get('volume_m3_extensive'))}")
        residual = result.get("residuals") or {}
        check_ok = result.get("check_ok")
        missing = result.get("missing_phases") or []
        reasons = "; ".join(
            f"{m.get('phase')}:{m.get('reason')} ({m.get('detail') or ''})" for m in missing)
        self.preview_constraints_label.setText(
            f"约束：有效 IC {len(result.get('valid_ic') or {})} 项；"
            f"水相 DC {len((result.get('DC') or {}).get('aqueous') or [])} 项；"
            f"固相 DC {len((result.get('DC') or {}).get('solid') or [])} 项；"
            f"残差检查通过={_fmt(check_ok)}；缺相/不可用原因: {reasons or '—'}")
        # IC table
        ic = result.get("valid_ic") or {}
        bic = result.get("bIC") or []
        ic_keys = list(ic.keys())
        self.preview_ic_table.setRowCount(len(ic_keys))
        for i, key in enumerate(ic_keys):
            vals = [key, _fmt(ic.get(key)), _fmt(bic[i] if i < len(bic) else None),
                    "有效 IC"]
            for j, val in enumerate(vals):
                self.preview_ic_table.setItem(i, j, _item(val))
        # DC table
        dc = result.get("DC") or {}
        dc_rows = []
        for rec in dc.get("aqueous") or []:
            dc_rows.append(["aqueous", rec.get("species"), _fmt(rec.get("amount_mol_kgw"))])
        for rec in dc.get("solid") or []:
            dc_rows.append(["solid", rec.get("species") or rec.get("phase"),
                            _fmt(rec.get("amount_mol_kgw"))])
        self.preview_dc_table.setRowCount(len(dc_rows))
        for i, vals in enumerate(dc_rows):
            for j, val in enumerate(vals):
                self.preview_dc_table.setItem(i, j, _item(val or ""))
        # residuals table
        res_rows = []
        for key in ("mole_charge_balance", "oxygen_balance", "charge_axis",
                    "affinity_gap", "rMB_max", "passed"):
            res_rows.append([key, _fmt(residual.get(key)),
                             _fmt(check_ok if key == "passed" else residual.get(key))
                             if key == "passed" else "—"])
        self.preview_residuals_table.setRowCount(len(res_rows))
        for i, vals in enumerate(res_rows):
            for j, val in enumerate(vals):
                self.preview_residuals_table.setItem(i, j, _item(val))
        # saturation table
        sat = result.get("saturation") or []
        self.preview_saturation_table.setRowCount(len(sat))
        for i, rec in enumerate(sat):
            bounds = rec.get("bounds") or {}
            reason = rec.get("reason") or ""
            notes = []
            if reason:
                notes.append(reason)
            if rec.get("state") == "missing":
                notes.append("缺相")
            vals = [
                rec.get("phase"), _fmt(rec.get("in_group")),
                _fmt(rec.get("amount_mol_kgw")), _fmt(rec.get("saturation_index")),
                rec.get("state") or "",
                _fmt(rec.get("stock_mol_kgw")),
                _fmt(bounds.get("lower_mol_kgw")), _fmt(bounds.get("upper_mol_kgw")),
                bounds.get("mode") or "—",
                "; ".join(notes) or "—",
            ]
            for j, val in enumerate(vals):
                self.preview_saturation_table.setItem(i, j, _item(val))
        self.preview_saturation_table.resizeColumnsToContents()
        self.preview_missing_label.setText(
            "缺相/不可用记录：" + (reasons or "无"))
        location = result.get("failure_location")
        if isinstance(location, dict):
            guide = md.preview_failure_guide(location.get("location"))
            parts = [
                f"样品 {_fmt(location.get('sample') or sample)}",
                f"失败位置 {_fmt(location.get('location'))}（面板 {_fmt(location.get('panel'))}，"
                f"阶段 {_fmt(location.get('stage'))}/索引 {_fmt(location.get('stage_index'))}，"
                f"供液/配方 {_fmt(location.get('fluid') or location.get('fluid_key'))}，"
                f"材料 {_fmt(location.get('material_label'))}，相/组 {_fmt(location.get('group') or location.get('phase'))}，"
                f"格号 {_fmt(location.get('cell_id'))}）",
                f"输入字段 {location.get('input_field') or guide['input_field']}",
                f"上游修正 {location.get('upstream_fix') or guide['upstream_fix']}",
                f"信息 {location.get('message') or '—'}",
            ]
            self.preview_location_label.setText("失败定位：" + " · ".join(parts))
        elif ok:
            policy = result.get("guess_policy") or {}
            if policy:
                self.preview_location_label.setText(
                    f"样品 {_fmt(sample)} · 未失败 · 初猜策略 请求={_fmt(policy.get('requested'))} "
                    f"实际={_fmt(policy.get('strategy'))} 使用父态={_fmt(policy.get('parent_used'))} "
                    f"回退冷AIA={_fmt(policy.get('fallback_to_AIA'))} "
                    f"保留原输入={_fmt(policy.get('original_input_preserved'))}")
            else:
                self.preview_location_label.setText(f"样品 {_fmt(sample)} · 未失败 · 冷初猜 AIA")
        else:
            guide = md.preview_failure_guide(result.get("location"))
            self.preview_location_label.setText(
                f"失败定位：样品 {_fmt(sample)} · 输入字段 {guide['input_field']} · 上游修正 {guide['upstream_fix']}")

    def _on_save_preview_clicked(self) -> None:
        self.save_preview_to_workspace()

    def save_preview_to_workspace(self, name="cell_preview", out_path=None) -> dict:
        if not self.preview_result:
            res = {"ok": False, "error": "尚无预览结果可保存"}
            self.status_label.setText(res["error"])
            return res
        try:
            res = self.workspace.save_preview(
                self.preview_result, name=name, out_path=out_path)
        except (mw.WorkspaceError, OSError, ValueError, TypeError) as exc:
            res = {"ok": False, "error": str(exc)}
            self.status_label.setText(f"保存预览失败：{exc}")
            return res
        self.status_label.setText(
            f"预览已保存到工作区：{res.get('path')}（SHA {res.get('sha256')}，不写正式 A0）")
        self._project_log(f"保存预览 {name} → {res.get('path')}")
        return res

    # --- workspace --------------------------------------------------------
    def _set_workspace_label(self) -> None:
        if hasattr(self, "workspace_root_label"):
            self.workspace_root_label.setText(
                f"{self.root}（工作区文件/导出/预览均写此临时根；不写正式 A0/请求/端点）")

    def _fill_workspace_fields(self) -> None:
        if not self.project_name_edit.text().strip() and self._title:
            self.project_name_edit.setText(self._title)
        if not self.project_notes_edit.text().strip() and self._notes:
            self.project_notes_edit.setText(self._notes)

    def _fill_workspace_status_line(self) -> None:
        summary = self.workspace.summary() if self.workspace else {"loaded": False}
        if summary.get("loaded"):
            self.project_status_label.setText(
                f"工作区项目已载入：{summary.get('name')} · 引擎 {summary.get('engine')} · "
                f"数据源 {summary.get('data_source_id')} · 路径 {summary.get('path')} · "
                f"schema {summary.get('schema')} · legacy={summary.get('legacy')} · "
                f"recovered={summary.get('recovered_from_backup')}")
        elif not self.project_status_label.text().startswith("尚未"):
            self.project_status_label.setText("尚未打开工作区项目")

    def refresh_project_list(self) -> list[dict]:
        rows = []
        try:
            rows = self.workspace.list_projects()
        except (OSError, ValueError):
            rows = []
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        for row in rows:
            label = f"{row.get('name')} · {row.get('path')}"
            if row.get("legacy"):
                label += " · 旧项目"
            if not row.get("valid"):
                label += " · 损坏"
            self.project_combo.addItem(label, row.get("path"))
        self.project_combo.blockSignals(False)
        return rows

    def _project_log(self, text: str) -> None:
        if hasattr(self, "project_log"):
            self.project_log.appendPlainText(text)
        self.status_label.setText(text)

    def stage_file(self, export, path=None):
        if self._read_only:
            return False
        if path is None:
            choose = QFileDialog.getSaveFileName if export else QFileDialog.getOpenFileName
            path, _ = choose(self, "GEMS 阶段模型", str(self.workspace.root), "JSON (*.json)")
        if not path:
            return False
        try:
            if export:
                spec = self.preview_input() if self.preview_input else self.spec
                mw.export_stages(spec, path)
            else:
                spec = mw.import_stages(path)
                self.close_workspace_project()
                self.load_spec(spec, revision_id="", title=spec.get("name", ""), notes="")
                self.draftRequested.emit(copy.deepcopy(spec), "导入阶段模型")
        except (mw.WorkspaceError, ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            self._project_log(f"阶段文件未通过，请检查配方与温压包　{exc}")
            return False
        self._project_log(f"阶段模型已{'导出' if export else '导入'}　{path}")
        return True

    def _sync_workspace_project(self) -> None:
        if not self.workspace.project:
            return
        p = self.workspace.project
        p["name"] = self.project_name_edit.text().strip() or p.get("name") or "project"
        p["notes"] = self.project_notes_edit.text().strip()
        p["spec"] = copy.deepcopy(self.spec)
        p["decisions"] = copy.deepcopy(self.decisions)
        p["engine"] = (self.decisions.get("engine")
                       or self.spec.get("chemistry_engine") or p.get("engine"))

    def new_workspace_project(self, name: str | None = None, target=None) -> dict:
        if not self.spec:
            return {"ok": False, "error": "尚未载入修订"}
        title = (name or self.project_name_edit.text().strip() or self._title
                 or self._revision_id or "modeling-project")
        notes = self.project_notes_edit.text().strip() or self._notes
        try:
            summary = self.workspace.new_project(
                title, self.spec, self.decisions,
                revision_id=self._revision_id or None, notes=notes)
        except (mw.WorkspaceError, OSError, ValueError, TypeError) as exc:
            self._project_log(f"新建项目失败：{exc}")
            return {"ok": False, "error": str(exc)}
        self.project_name_edit.setText(title)
        self.project_notes_edit.setText(notes)
        self._current_project_path = None
        self._project_log(
            f"新建工作区项目：{title}（engine={summary.get('engine')}, "
            f"source={summary.get('data_source_id')}, 尚未保存）")
        if target:
            return self.save_workspace_project(target)
        self._fill_workspace_status_line()
        return {"ok": True, "summary": summary}

    def save_workspace_project(self, target=None, note: str | None = None) -> dict:
        if not self.spec:
            return {"ok": False, "error": "尚未载入修订"}
        if not self.workspace.project:
            created = self.new_workspace_project()
            if not created.get("ok"):
                return created
        self._sync_workspace_project()
        if target is None:
            edited = self.project_path_edit.text().strip()
            if edited:
                target = edited
            elif self._current_project_path:
                target = self._current_project_path
        try:
            res = self.workspace.save(target, note=note)
        except (mw.WorkspaceError, OSError, ValueError, TypeError) as exc:
            self._project_log(f"保存项目失败：{exc}")
            return {"ok": False, "error": str(exc)}
        self._current_project_path = res["path"]
        self.project_path_edit.setText(res["path"])
        self.refresh_project_list()
        self.project_status_label.setText(
            f"已保存：{res['path']} · SHA {res['sha256']} · {res['bytes']} bytes · "
            f"备份={res.get('backup') or '—'} · 不写正式 A0/修订")
        self._project_log(f"保存项目 → {res['path']} (SHA {res['sha256']})")
        return res

    def open_workspace_project(self, target=None) -> dict:
        path = target or self.project_path_edit.text().strip() or self.project_combo.currentData()
        if not path:
            res = {"ok": False, "error": "没有指定要打开的项目路径"}
            self.project_status_label.setText(res["error"])
            return res
        try:
            opened = self.workspace.open_project(str(path))
        except (mw.WorkspaceError, OSError, ValueError, TypeError) as exc:
            self.project_status_label.setText(f"打开失败：{exc}")
            self._project_log(f"打开项目失败：{path} -> {exc}")
            return {"ok": False, "error": str(exc)}
        payload = self.workspace.project or {}
        spec = copy.deepcopy(payload.get("spec") or {})
        if not isinstance(spec.get("modeling_decisions"), dict):
            spec["modeling_decisions"] = copy.deepcopy(
                payload.get("decisions") or md.default_decisions(spec))
        self._current_project_path = str(self.workspace.path) if self.workspace.path else str(path)
        self.project_path_edit.setText(self._current_project_path)
        self.project_name_edit.setText(str(payload.get("name") or ""))
        self.project_notes_edit.setText(str(payload.get("notes") or ""))
        # Load the reconstructed spec/decisions; also emit to host editor.
        self.load_spec(spec, revision_id=payload.get("source_revision_id") or "",
                       title=payload.get("name") or "", notes=payload.get("notes") or "")
        msg = (f"打开工作区项目：{opened.get('summary', {}).get('name')} · "
               f"path={self._current_project_path} · legacy={opened.get('legacy')} · "
               f"checksum_ok={opened.get('checksum_ok')} · "
               f"recovered={opened.get('recovered_from_backup')} · "
               f"issues={opened.get('issues')}")
        self.project_status_label.setText(msg)
        self._project_log(msg)
        self.statusChanged.emit(msg)
        self.draftRequested.emit(copy.deepcopy(self.spec), "从工作区项目重新载入")
        return {"ok": True, "open": opened, "summary": opened.get("summary"),
                "spec": copy.deepcopy(self.spec), "decisions": copy.deepcopy(self.decisions)}

    def close_workspace_project(self) -> dict:
        if self.workspace.project:
            name = self.workspace.project.get("name")
            self.workspace.close()
            self._current_project_path = None
            self.project_path_edit.clear()
            self.project_status_label.setText("项目已关闭（磁盘文件保留，可用列表/路径重新打开）")
            self._project_log(f"关闭项目：{name}")
            self._fill_workspace_status_line()
            self.project_status_label.setText("项目已关闭（磁盘文件保留，可用列表/路径重新打开）")
            return {"ok": True, "closed": name}
        self.project_status_label.setText("当前没有打开的项目")
        return {"ok": True, "closed": None}

    def check_workspace_project(self, target=None) -> dict:
        path = target or self._current_project_path or self.project_path_edit.text().strip()
        if not path:
            res = {"ok": False, "error": "没有可检查的项目路径"}
            self.project_status_label.setText(res["error"])
            return res
        try:
            report = self.workspace.check_project(str(path))
        except (mw.WorkspaceError, OSError, ValueError, TypeError) as exc:
            report = {"ok": False, "errors": [str(exc)], "path": str(path)}
        self.last_project_check = report
        msg = (f"项目检查：path={report.get('path')}；ok={report.get('ok')}；"
               f"json_valid={report.get('json_valid')}；schema_ok={report.get('schema_ok')}；"
               f"checksum_ok={report.get('checksum_ok')}；backup_valid={report.get('backup_valid')}；"
               f"recoverable={report.get('recoverable')}；legacy={report.get('legacy')}；"
               f"modeling_ok={report.get('modeling_ok')}；"
               f"errors={report.get('errors') or report.get('file_errors')}")
        self.project_status_label.setText(msg)
        self._project_log(msg)
        return report

    def recover_workspace_project(self, target=None) -> dict:
        path = target or self._current_project_path or self.project_path_edit.text().strip()
        if not path:
            res = {"ok": False, "error": "没有可恢复的项目路径"}
            self.project_status_label.setText(res["error"])
            return res
        try:
            rec = self.workspace.recover_project(str(path))
        except (mw.WorkspaceError, OSError, ValueError, TypeError) as exc:
            res = {"ok": False, "error": str(exc)}
            self.project_status_label.setText(f"恢复失败：{exc}")
            self._project_log(f"恢复失败：{path} -> {exc}")
            return res
        payload = self.workspace.project or {}
        spec = copy.deepcopy(payload.get("spec") or {})
        if not isinstance(spec.get("modeling_decisions"), dict):
            spec["modeling_decisions"] = copy.deepcopy(
                payload.get("decisions") or md.default_decisions(spec))
        self._current_project_path = rec.get("path")
        self.project_path_edit.setText(rec.get("path") or "")
        self.project_name_edit.setText(str(payload.get("name") or ""))
        self.project_notes_edit.setText(str(payload.get("notes") or ""))
        self.load_spec(spec, revision_id=payload.get("source_revision_id") or "",
                       title=payload.get("name") or "", notes=payload.get("notes") or "")
        msg = (f"已从备份恢复：{rec.get('path')}；来源 {rec.get('recovered_from')}；"
               f"损坏副本 {rec.get('corrupted_copy')}；SHA {rec.get('sha256')}")
        self.project_status_label.setText(msg)
        self._project_log(msg)
        self.statusChanged.emit(msg)
        self.draftRequested.emit(copy.deepcopy(self.spec), "从工作区备份恢复项目")
        return {"ok": True, "recover": rec, "spec": copy.deepcopy(self.spec)}

    def export_cells(self, dataset=None, cell_index=None, out_path=None) -> dict:
        if not self.spec:
            res = {"ok": False, "error": "尚未载入修订"}
            self.export_status_label.setText(res["error"])
            return res
        if not self.workspace.project:
            created = self.new_workspace_project()
            if not created.get("ok"):
                return created
        self._sync_workspace_project()
        if dataset is None:
            dataset = self.export_dataset_edit.text().strip() or None
        if cell_index is None:
            spin = int(self.export_cell_spin.value())
            cell_index = None if spin < 0 else spin
        try:
            res = self.workspace.export_cells(
                dataset=dataset, cell_index=cell_index, out_path=out_path)
        except (mw.WorkspaceError, OSError, ValueError, TypeError, KeyError) as exc:
            res = {"ok": False, "error": str(exc)}
            self.export_status_label.setText(f"逐格导出失败：{exc}")
            self._project_log(f"逐格导出失败：{exc}")
            return res
        text = (f"逐格 CSV：{res.get('path')} · 行数 {res.get('rows')} · 列数 "
                f"{len(res.get('columns') or [])} · SHA {res.get('sha256')} · "
                f"metadata {res.get('metadata_path')} · 不写正式 A0")
        self.export_status_label.setText(text)
        self._project_log("导出 " + text)
        return res

    # dialog/journal helpers ------------------------------------------------
    def _on_open_project_clicked(self) -> None:
        path = self.project_path_edit.text().strip() or self.project_combo.currentData()
        if not path:
            return
        self.open_workspace_project(str(path))

    def _choose_open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "打开建模工作区项目或旧项目 JSON", str(self.root),
            "JSON 项目 (*.json);;所有文件 (*)")
        if path:
            self.project_path_edit.setText(path)
            self.open_workspace_project(path)

    def _on_export_cells_clicked(self) -> None:
        self.export_cells()
