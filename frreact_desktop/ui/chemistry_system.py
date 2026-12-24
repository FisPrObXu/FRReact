"""Chemistry System page: model chemistry, database compatibility and phases."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QGridLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)


class ChemistrySystemPage(QWidget):
    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._build()
        context.catalogChanged.connect(self.refresh)
        self.refresh()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        header = QHBoxLayout()
        title = QLabel("化学体系 · 模型 / 数据库 / 流体 / 矿物相")
        title.setStyleSheet("font-size:16px; font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(QLabel("项目"))
        self.project_combo = QComboBox()
        self.project_combo.setMinimumWidth(180)
        header.addWidget(self.project_combo)
        header.addWidget(QLabel("模型版本"))
        self.revision_combo = QComboBox()
        self.revision_combo.setMinimumWidth(220)
        header.addWidget(self.revision_combo)
        self.open_model_button = QPushButton("打开模型编辑器")
        self.open_database_button = QPushButton("打开数据库管理器")
        header.addWidget(self.open_model_button)
        header.addWidget(self.open_database_button)
        layout.addLayout(header)

        grid = QGridLayout()
        grid.setSpacing(8)
        self.database_box = QGroupBox("热力学数据库与相容性")
        db_layout = QVBoxLayout(self.database_box)
        self.database_info = QLabel("")
        self.database_info.setWordWrap(True)
        db_layout.addWidget(self.database_info)
        self.compat_info = QLabel("")
        self.compat_info.setWordWrap(True)
        db_layout.addWidget(self.compat_info)
        self.compat_table = QTableWidget(0, 2)
        self.compat_table.setHorizontalHeaderLabels(["要求矿物相", "状态"])
        self.compat_table.verticalHeader().setVisible(False)
        self.compat_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.compat_table.setMaximumHeight(180)
        self.compat_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        db_layout.addWidget(self.compat_table, 1)
        grid.addWidget(self.database_box, 0, 0)

        self.fluid_box = QGroupBox("初始流体与温压")
        fluid_layout = QVBoxLayout(self.fluid_box)
        self.fluid_info = QLabel("")
        self.fluid_info.setWordWrap(True)
        fluid_layout.addWidget(self.fluid_info)
        self.composition_table = QTableWidget(0, 2)
        self.composition_table.setHorizontalHeaderLabels(["组分", "浓度"])
        self.composition_table.verticalHeader().setVisible(False)
        self.composition_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.composition_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        fluid_layout.addWidget(self.composition_table, 1)
        grid.addWidget(self.fluid_box, 0, 1)

        self.minerals_box = QGroupBox("矿物相与有限库存")
        mineral_layout = QVBoxLayout(self.minerals_box)
        self.minerals_table = QTableWidget(0, 5)
        self.minerals_table.setHorizontalHeaderLabels(
            ["矿物相", "角色", "初始库存 mol", "有限库存", "数据库"])
        self.minerals_table.verticalHeader().setVisible(False)
        self.minerals_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.minerals_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        mineral_layout.addWidget(self.minerals_table, 1)
        grid.addWidget(self.minerals_box, 1, 0)

        self.stages_box = QGroupBox("流体阶段与温度历史")
        stage_layout = QVBoxLayout(self.stages_box)
        self.stages_table = QTableWidget(0, 4)
        self.stages_table.setHorizontalHeaderLabels(["阶段", "流体", "温度 °C", "时长 yr"])
        self.stages_table.verticalHeader().setVisible(False)
        self.stages_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.stages_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        stage_layout.addWidget(self.stages_table, 1)
        grid.addWidget(self.stages_box, 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid, 1)


        self.project_combo.currentIndexChanged.connect(self._project_changed)
        self.revision_combo.currentIndexChanged.connect(self._show_revision)
        self.open_model_button.clicked.connect(
            lambda: self.context.open_tab("model", {}))
        self.open_database_button.clicked.connect(
            lambda: self.context.open_tab("databases", {}))

    # ---------------------------------------------------------------- refresh
    def refresh(self) -> None:
        current = self.project_combo.currentData()
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        for project in self.context.catalog.list_projects():
            self.project_combo.addItem(project["title"] or project["name"], project["id"])
        if current:
            index = self.project_combo.findData(current)
            if index >= 0:
                self.project_combo.setCurrentIndex(index)
        self.project_combo.blockSignals(False)
        self._project_changed()

    def _project_changed(self) -> None:
        project_id = self.project_combo.currentData()
        current = self.revision_combo.currentData()
        self.revision_combo.blockSignals(True)
        self.revision_combo.clear()
        if project_id:
            for revision in self.context.project_service.list_revisions(str(project_id)):
                self.revision_combo.addItem(
                    f"{revision['name']} · {revision['title']}", revision["id"])
        if current:
            index = self.revision_combo.findData(current)
            if index >= 0:
                self.revision_combo.setCurrentIndex(index)
        self.revision_combo.blockSignals(False)
        self._show_revision()

    def _show_revision(self) -> None:
        revision_id = self.revision_combo.currentData()
        if not revision_id:
            self._clear()
            return
        rows = self.context.catalog.query(
            "SELECT * FROM model_revisions WHERE id=?", (revision_id,))
        if not rows:
            return
        revision = dict(rows[0])
        import json

        spec = json.loads(revision["spec_json"] or "{}")
        database_id = str(spec.get("database_id") or "")
        database = (self.context.database_manager.get(database_id)
                    if database_id else None)
        minerals = [m for m in (spec.get("minerals") or []) if m.get("name")]
        names = [str(m["name"]) for m in minerals]
        report = self.context.database_manager.compatibility(database_id, names) \
            if database and hasattr(self.context.database_manager, "compatibility") else None
        if report is None:
            from ..core.databases import compatibility_for
            report = compatibility_for(database, names)

        if database:
            self.database_info.setText(
                f"数据库：{database.get('name') or database_id}\n"
                f"SHA-256：{str(database.get('sha256') or '')[:32]}…\n"
                f"元素 {len(database.get('elements') or [])} · "
                f"水溶液物种 {len(database.get('species') or [])} · "
                f"矿物相 {len(database.get('minerals') or [])}")
        else:
            self.database_info.setText("未选择热力学数据库；预检将阻止正式计算。")
        if report:
            if not report.required:
                summary = "当前模型版本未定义矿物相；请在模型编辑器中补充初始矿物库存"
            elif report.ok:
                summary = "✅ 相容：全部要求矿物相均在数据库中"
            else:
                summary = f"⚠ 缺失 {len(report.missing)} 个矿物相，预检将阻止计算"
            self.compat_info.setText(
                summary
                + (f"；多形/名称替换 {len(report.substituted)} 处，需科研确认"
                   if report.substituted else ""))
            self.compat_info.setStyleSheet(
                "color:#2f855a;" if report.ok else "color:#c53030;")
            self.compat_table.setRowCount(0)
            for index, name in enumerate(report.required):
                status = "存在"
                if name in report.missing:
                    status = "缺失"
                elif any(item.startswith(f"{name} →") for item in report.substituted):
                    status = "名称/定义不同（显式替换）"
                self.compat_table.insertRow(index)
                self.compat_table.setItem(index, 0, QTableWidgetItem(name))
                item = QTableWidgetItem(status)
                if status != "存在":
                    item.setForeground(Qt.red if status == "缺失" else Qt.darkYellow)
                self.compat_table.setItem(index, 1, item)
        else:
            self.compat_info.setText("")
            self.compat_table.setRowCount(0)

        from ..core.chemistry import GEMS, summary as chemistry_summary, review
        gem = spec.get("chemistry_engine") == GEMS
        if gem:
            self.database_info.setText(chemistry_summary(spec))
            self.compat_table.setRowCount(0)
            self.compat_info.setStyleSheet("color:#895208;")
            try:
                issues = review(spec)["review"]["warnings"]
            except (TypeError, ValueError, OSError, KeyError) as exc:
                issues = [str(exc)]
            self.compat_info.setText("仅核对配置 · " + "，".join(issues))
        fluid = spec.get("fluid") or {}
        composition = fluid.get("composition") or {}
        gas = spec.get("gas") or {}
        kinetics = spec.get("kinetics") or {}
        self.fluid_info.setText(
            f"初始流体：{fluid.get('name', '—')}（{fluid.get('unit', 'mol/kgw')}）\n"
            f"温度 {spec.get('temperature_C')} °C · 压力 {spec.get('pressure_Pa')} Pa\n"
            f"气相：{'启用 ' + ','.join(gas.get('components') or []) if gas.get('enabled') else '关闭'}"
            f" · 动力学：{kinetics.get('mode', '—')}/{kinetics.get('rate_law', '—')}")
        self.composition_table.setRowCount(0)
        for index, (element, value) in enumerate(composition.items()):
            self.composition_table.insertRow(index)
            self.composition_table.setItem(index, 0, QTableWidgetItem(str(element)))
            self.composition_table.setItem(index, 1, QTableWidgetItem(
                f"{float(value):.6g} {fluid.get('unit', 'mol/kgw')}"))

        self.minerals_table.setRowCount(0)
        for index, mineral in enumerate(minerals):
            name = str(mineral.get("name") or "")
            status = "存在"
            if name in (report.missing if report else []):
                status = "缺失"
            elif report and any(item.startswith(f"{name} →") for item in report.substituted):
                status = "显式替换"
            if gem:
                status = "待核对映射"
            self.minerals_table.insertRow(index)
            self.minerals_table.setItem(index, 0, QTableWidgetItem(name))
            self.minerals_table.setItem(index, 1, QTableWidgetItem(str(mineral.get("role", ""))))
            self.minerals_table.setItem(index, 2, QTableWidgetItem(
                f"{float(mineral.get('inventory_mol') or 0):g}"))
            self.minerals_table.setItem(index, 3, QTableWidgetItem(
                "是" if mineral.get("finite", True) else "否"))
            item = QTableWidgetItem(status)
            if status != "存在":
                item.setForeground(Qt.red if status == "缺失" else Qt.darkYellow)
            self.minerals_table.setItem(index, 4, item)

        self.stages_table.setRowCount(0)
        for index, stage in enumerate(spec.get("stages") or []):
            self.stages_table.insertRow(index)
            self.stages_table.setItem(index, 0, QTableWidgetItem(
                str(stage.get("duration_label") or f"阶段 {index + 1}")))
            self.stages_table.setItem(index, 1, QTableWidgetItem(str(stage.get("fluid", ""))))
            self.stages_table.setItem(index, 2, QTableWidgetItem(
                f"{float(stage.get('temperature_C') or 0):g}"))
            duration = float(stage.get("duration_s") or 0) / 31557600
            self.stages_table.setItem(index, 3, QTableWidgetItem(f"{duration:.1f}"))

    def _clear(self) -> None:
        self.database_info.setText("")
        self.compat_info.setText("")
        self.fluid_info.setText("")
        for table in (self.compat_table, self.composition_table,
                      self.minerals_table, self.stages_table):
            table.setRowCount(0)
