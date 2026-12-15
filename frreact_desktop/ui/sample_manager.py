"""Sample Manager: browse and manage the Sample objects of desktop projects."""
from __future__ import annotations

import json

from PySide6.QtCore import Qt
from ..core.object_model import utc_now
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)


class SampleManagerPage(QWidget):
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
        title = QLabel("样品管理 · 几何 / 来源 / 三维入口")
        title.setStyleSheet("font-size:16px; font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        self.refresh_button = QPushButton("刷新")
        self.open_button = QPushButton("打开三维 CT")
        self.rename_button = QPushButton("重命名标题")
        header.addWidget(self.rename_button)
        header.addWidget(self.open_button)
        header.addWidget(self.refresh_button)
        layout.addLayout(header)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["项目", "样品", "标题", "形状 XYZ", "体元 m", "来源", "创建"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        layout.addWidget(self.table, 1)

        self.refresh_button.clicked.connect(self.refresh)
        self.open_button.clicked.connect(self._open_selected)
        self.rename_button.clicked.connect(self._rename)
        self.table.doubleClicked.connect(self._open_selected)

    def refresh(self) -> None:
        rows = self.context.catalog.query(
            "SELECT s.*, p.title AS project_title FROM samples s"
            " LEFT JOIN projects p ON p.id=s.project_id"
            " ORDER BY p.title, s.name")
        self.table.setRowCount(0)
        for row in rows:
            index = self.table.rowCount()
            self.table.insertRow(index)
            project_item = QTableWidgetItem(row["project_title"] or row["project_id"])
            project_item.setData(Qt.UserRole, row["id"])
            self.table.setItem(index, 0, project_item)
            self.table.setItem(index, 1, QTableWidgetItem(row["name"]))
            self.table.setItem(index, 2, QTableWidgetItem(row["title"] or ""))
            shape = json.loads(row["shape_json"] or "null") or []
            spacing = json.loads(row["spacing_json"] or "null") or []
            self.table.setItem(index, 3, QTableWidgetItem(
                " × ".join(str(v) for v in shape) if shape else "—"))
            self.table.setItem(index, 4, QTableWidgetItem(
                " × ".join(f"{float(v):.4g}" for v in spacing) if spacing else "—"))
            source = QTableWidgetItem(row["source_path"] or "—")
            source.setToolTip(row["source_path"] or "")
            self.table.setItem(index, 5, source)
            self.table.setItem(index, 6, QTableWidgetItem(str(row["created"] or "")))

    def _selected(self) -> str:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return ""
        item = self.table.item(rows[0].row(), 0)
        return str(item.data(Qt.UserRole)) if item else ""

    def _open_selected(self) -> None:
        sample_id = self._selected()
        if not sample_id:
            QMessageBox.information(self, "未选择", "请先选择一个样品。")
            return
        row = self.context.catalog.query(
            "SELECT f.id FROM field_sets f JOIN runs r ON r.id=f.run_id"
            " WHERE r.sample_id=? ORDER BY CASE WHEN f.format='raw' THEN 0 ELSE 1 END,"
            " f.created LIMIT 1", (sample_id,))
        if not row:
            QMessageBox.information(self, "无空间数据", "该样品尚无已登记的空间场数据集。")
            return
        self.context.open_tab("view3d", {"field_set_id": row[0]["id"]})

    def _rename(self) -> None:
        sample_id = self._selected()
        if not sample_id:
            return
        row = self.context.catalog.query("SELECT * FROM samples WHERE id=?", (sample_id,))
        if not row:
            return
        current = row[0]["title"] or row[0]["name"]
        text, ok = QInputDialog.getText(self, "重命名样品标题", "标题：", text=str(current))
        if not ok or not text.strip():
            return
        self.context.catalog.execute(
            "UPDATE samples SET title=?, updated=? WHERE id=?",
            (text.strip(), utc_now(), sample_id))
        self.context.catalog.audit("rename_sample", "sample", sample_id,
                                   {"title": text.strip()})
        self.context.changed()
        self.refresh()
