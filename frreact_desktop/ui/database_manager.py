"""Database Manager page: registry, user imports, content and compatibility."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QPlainTextEdit, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)


class DatabaseManagerPage(QWidget):
    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._build()
        context.catalogChanged.connect(self.refresh)
        self.refresh()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel("数据库管理器 · 热力学数据库")
        title.setStyleSheet("font-size:16px; font-weight:600;")
        header.addWidget(title)
        self.engine = QComboBox()
        self.engine.addItems(["PhreeqcRM", "GEMS3K"])
        header.addWidget(self.engine)
        header.addStretch(1)
        self.design_chemistry = QPushButton("选择数据库 · 独立化学建模…")
        self.design_chemistry.clicked.connect(self._open_chemistry)
        header.addWidget(self.design_chemistry)
        self.open_model = QPushButton("返回模型编辑器")
        header.addWidget(self.open_model)
        self.register_button = QPushButton("登记数据库文件…")
        self.compare_button = QPushButton("对比所选数据库")
        self.compat_button = QPushButton("与当前模型做相容性检查")
        header.addWidget(self.register_button)
        header.addWidget(self.compare_button)
        header.addWidget(self.compat_button)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Horizontal)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["数据库", "版本", "引擎", "元素", "水溶物种", "矿物相", "SHA-256"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        splitter.addWidget(self.table)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.gem_table = QTableWidget(0,6)
        self.gem_table.setHorizontalHeaderLabels(["用途","数据源或体系","组分","物种","相","摘要"])
        self.gem_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.gem_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.gem_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.gem_table.verticalHeader().hide()
        self.gem_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        splitter.insertWidget(1,self.gem_table)
        self.gem_table.hide()
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setPlaceholderText("选择数据库查看元素、物种与矿物相清单。")
        right_layout.addWidget(self.detail, 1)
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("模型修订"))
        self.revision_combo = QComboBox()
        self.revision_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.revision_combo.setMinimumContentsLength(10)
        model_row.addWidget(self.revision_combo, 1)
        right_layout.addLayout(model_row)
        splitter.addWidget(right)
        self.splitter = splitter
        splitter.setSizes([600,0,420])
        layout.addWidget(splitter, 1)
        ht_row = QHBoxLayout()
        self.continuous_button = QPushButton("连续温压库…")
        self.continuous_button.clicked.connect(self._open_continuous)
        ht_row.addWidget(self.continuous_button)
        self.hot_button = QPushButton("高温定点库…")
        self.hot_button.clicked.connect(self._open_tables)
        ht_row.addWidget(self.hot_button)
        ht_row.addStretch()
        layout.addLayout(ht_row)


        self.register_button.clicked.connect(self._register)
        self.compare_button.clicked.connect(self._compare)
        self.compat_button.clicked.connect(self._check_compatibility)
        self.table.itemSelectionChanged.connect(self._show_detail)
        self.context.projectChanged.connect(lambda _: self._reload_revisions())
        self.engine.currentIndexChanged.connect(self.refresh)
        self.revision_combo.currentIndexChanged.connect(self._show_systems)
        self.gem_table.itemSelectionChanged.connect(self._system_detail)
        self.open_model.clicked.connect(self._edit_model)

    def _open_continuous(self):
        from frreact_core.geochemistry import component_ht, continuous_ht
        from .continuous_ht import ContinuousDialog, MineralDialog
        if ((component_ht.HOME / "index.json").is_file()
                and not (continuous_ht.HOME / "index.json").is_file()):
            dialog = MineralDialog(component_ht.SPEQ, parent=self)
        else:
            dialog = ContinuousDialog(next(iter(self.selected_ids()), None), self)
        dialog.exec()
        dialog.deleteLater()

    def _open_tables(self):
        from .high_temperature import HighTemperatureDialog
        dialog = HighTemperatureDialog(self)
        dialog.exec()
        dialog.deleteLater()

    def _open_chemistry(self):
        from .gem_source_picker import GemSourcePicker
        dialog = GemSourcePicker(self, chemistry_only=True)
        dialog.exec()
        dialog.deleteLater()

    def _edit_model(self):
        rid=self.revision_combo.currentData()
        if rid:
            self.context.open_tab("model",{"revision_id":rid})

    def _show_systems(self):
        if self.engine.currentText()!="GEMS3K":
            return
        from ..core.gem_catalogue import inventory
        rid=self.revision_combo.currentData()
        self.open_model.setEnabled(bool(rid))
        self.gem_table.setRowCount(0)
        self.detail.clear()
        if not rid:
            self.detail.setPlainText("点击上方“选择数据库 · 独立化学建模…”即可新建或重开化学草稿，无需 CT 项目。")
            return
        try:
            records=list(inventory(self.context.project_service.model_spec(str(rid))))
        except (KeyError,TypeError,ValueError,OSError) as exc:
            self.detail.setPlainText(f"模型修订 {rid} 缺少可用的体系信息。{exc}")
            return
        self.gem_table.setRowCount(len(records))
        for i,(values,detail) in enumerate(records):
            for j,value in enumerate(values):
                item=QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                if not j:
                    item.setData(Qt.UserRole,"\n".join(detail))
                self.gem_table.setItem(i,j,item)
        self.gem_table.selectRow(0)

    def _system_detail(self):
        item=self.gem_table.item(self.gem_table.currentRow(),0)
        if item and self.engine.currentText()=="GEMS3K":
            self.detail.setPlainText(item.data(Qt.UserRole))

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        from frreact_core.geochemistry import component_ht, continuous_ht
        from .continuous_ht import tr_text
        gem=self.engine.currentText()=="GEMS3K"
        for w in (self.register_button,self.compare_button,self.compat_button,self.table,self.hot_button,
                  self.continuous_button):
            w.setVisible(not gem)
        independent = (component_ht.HOME / "index.json").is_file()
        continuous = (continuous_ht.HOME / "index.json").is_file()
        self.continuous_button.setEnabled(continuous or independent)
        self.continuous_button.setText(tr_text("Continuous HT…", "连续温压库…") if continuous
                                       else tr_text("PyGCC components…", "PyGCC 组分检索…"))
        self.hot_button.setEnabled((continuous_ht.HOME.parent / "high_temperature/index.json").is_file())
        self.open_model.setVisible(gem)
        self.design_chemistry.setVisible(gem)
        self.gem_table.setVisible(gem)
        self.splitter.setSizes([0,550,465] if gem else [600,0,420])
        self.detail.clear()
        rows = [] if gem else self.context.database_manager.list()
        self.table.setRowCount(0)
        for row in rows:
            index = self.table.rowCount()
            self.table.insertRow(index)
            item = QTableWidgetItem(row["title"] or row["name"])
            item.setData(Qt.UserRole, row["id"])
            self.table.setItem(index, 0, item)
            self.table.setItem(index, 1, QTableWidgetItem(row["version"] or ""))
            self.table.setItem(index, 2, QTableWidgetItem(row["engine"] or ""))
            self.table.setItem(index, 3, QTableWidgetItem(str(len(row["elements"]))))
            self.table.setItem(index, 4, QTableWidgetItem(str(len(row["species"]))))
            self.table.setItem(index, 5, QTableWidgetItem(str(len(row["minerals"]))))
            self.table.setItem(index, 6, QTableWidgetItem((row["sha256"] or "")[:16]))
        if rows and not self.table.selectedItems():
            self.table.selectRow(0)
        self._reload_revisions()

    def _reload_revisions(self) -> None:
        current = self.revision_combo.currentData()
        self.revision_combo.blockSignals(True)
        self.revision_combo.clear()
        for project in self.context.catalog.list_projects():
            for revision in self.context.project_service.list_revisions(project["id"]):
                spec=revision["spec"]
                engine=spec.get("chemistry_engine","PhreeqcRM")
                if engine!=self.engine.currentText():
                    continue
                self.revision_combo.addItem(
                    f"{project['title'] or project['name']} · {revision['name']} · {revision['title'] or revision['id']}", revision["id"])
        if current:
            index = self.revision_combo.findData(current)
            if index >= 0:
                self.revision_combo.setCurrentIndex(index)

        self.revision_combo.blockSignals(False)
        self._show_systems()

    def selected_ids(self) -> list[str]:
        ids = []
        for index in self.table.selectionModel().selectedRows():
            item = self.table.item(index.row(), 0)
            if item and item.data(Qt.UserRole):
                ids.append(str(item.data(Qt.UserRole)))
        return ids

    def _show_detail(self) -> None:
        ids = self.selected_ids()
        if not ids:
            return
        database = self.context.database_manager.get(ids[0])
        if not database:
            return
        lines = [
            f"名称：{database['title'] or database['name']}",
            f"文件：{database['filename']}",
            f"版本：{database['version']}",
            f"引擎：{database['engine']}",
            f"SHA-256：{database['sha256']}",
            "",
            f"元素（{len(database['elements'])}）：",
            "  " + "、".join(database["elements"]),
            "",
            f"水溶物种（{len(database['species'])}）前 80 个：",
            "  " + "、".join(database["species"][:80]),
            "",
            f"矿物相（{len(database['minerals'])}）前 120 个：",
            "  " + "、".join(database["minerals"][:120]),
        ]
        from frreact_core.geochemistry.continuous_ht import PRIMARY, PARENTS
        if ids[0] in (PRIMARY, *PARENTS):
            from .continuous_ht import description
            lines[:0] = [description(ids[0]), ""]
        self.detail.setPlainText("\n".join(lines))

    # ---------------------------------------------------------------- actions
    def _register(self) -> None:
        self.engine.setCurrentIndex(0)
        path, _ = QFileDialog.getOpenFileName(
            self, "登记 PHREEQC 兼容数据库", "", "数据库文件 (*.dat *.db *.txt);;所有文件 (*)")
        if not path:
            return
        try:
            database = self.context.database_manager.register_file(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "登记失败", str(exc))
            return
        self.refresh()
        self.context.notify(
            f"已登记数据库 {database.name}：{len(database.elements)} 元素、"
            f"{len(database.minerals)} 矿物相、SHA-256 {database.sha256[:12]}…")

    def _compare(self) -> None:
        ids = self.selected_ids()
        if len(ids) < 2:
            QMessageBox.information(self, "选择数据库", "请选择两个数据库进行对比。")
            return
        report = self.context.database_manager.compare(ids[0], ids[1])
        text = [
            f"A：{report['a']}  (SHA {report['sha_a'][:12]}…)",
            f"B：{report['b']}  (SHA {report['sha_b'][:12]}…)",
            f"共有矿物相：{report['common_minerals']}",
            "",
            f"仅 A 有的矿物相（{len(report['only_a_minerals'])}）：",
            "  " + "、".join(report["only_a_minerals"][:80]),
            "",
            f"仅 B 有的矿物相（{len(report['only_b_minerals'])}）：",
            "  " + "、".join(report["only_b_minerals"][:80]),
            "",
            f"仅 A 有的元素：{'、'.join(report['only_a_elements'])}",
            f"仅 B 有的元素：{'、'.join(report['only_b_elements'])}",
        ]
        QMessageBox.information(self, "数据库对比", "\n".join(text))

    def _check_compatibility(self) -> None:
        ids = self.selected_ids()
        revision_id = self.revision_combo.currentData()
        if not ids or not revision_id:
            QMessageBox.information(self, "缺少选择", "请选择数据库与模型版本。")
            return
        spec = self.context.project_service.model_spec(str(revision_id))
        minerals = [str(item.get("name")) for item in spec.get("minerals", [])]
        report = self.context.database_manager.compatibility(ids[0], minerals)
        if report.ok:
            extra = ("\n\n以下为不同名称/定义，已显式列出而非静默替换：\n"
                     + "\n".join(report.substituted)) if report.substituted else ""
            QMessageBox.information(
                self, "数据库相容性",
                f"{report.database_name}：所需 {len(report.required)} 个矿物相全部存在。\n"
                f"数据库指纹 {report.database_sha256[:16]}…{extra}")
        else:
            QMessageBox.warning(
                self, "数据库不相容",
                f"{report.database_name} 缺少 {len(report.missing)} 个矿物相：\n"
                + "、".join(report.missing[:40])
                + "\n\n计算预检将阻止使用该数据库运行模型。")

    def select_database(self, database_id: str) -> None:
        if database_id=="gem-systems":
            self.engine.setCurrentText("GEMS3K")
            return
        self.engine.setCurrentText("PhreeqcRM")
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item and item.data(Qt.UserRole) == database_id:
                self.table.selectRow(row)
                break
