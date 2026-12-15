"""Side-by-side model version comparison dialog."""
from __future__ import annotations

import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from ..core.model_copy import diff_specs, list_copy_sources


class ModelCompareDialog(QDialog):
    def __init__(self, context, parent=None, *, left_revision: str = "",
                 right_revision: str = ""):
        super().__init__(parent)
        self.context = context
        self.setWindowTitle("模型版本比较")
        self.resize(1080, 720)
        self.sources = list_copy_sources(context.catalog)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.left = QComboBox()
        self.right = QComboBox()
        for combo in (self.left, self.right):
            combo.setMinimumWidth(520)
            for row in self.sources:
                combo.addItem(
                    f"{row['project_title']} · {row['name']} · {row['title'][:60]}", row["id"])
        self.left.currentIndexChanged.connect(self._refresh)
        self.right.currentIndexChanged.connect(self._refresh)
        form.addRow("左侧版本", self.left)
        form.addRow("右侧版本", self.right)
        layout.addLayout(form)
        swap = QPushButton("交换左右")
        swap.clicked.connect(self._swap)
        layout.addWidget(swap, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.summary = QLabel("选择两个版本后自动显示差异。")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["参数路径", "左侧值", "右侧值"])
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)
        close = QPushButton("关闭")
        close.clicked.connect(self.accept)
        layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        if left_revision:
            index = self.left.findData(left_revision)
            if index >= 0:
                self.left.setCurrentIndex(index)
        if right_revision:
            index = self.right.findData(right_revision)
            if index >= 0:
                self.right.setCurrentIndex(index)
        self._refresh()

    def _spec(self, combo: QComboBox) -> dict:
        revision_id = str(combo.currentData() or "")
        row = next((item for item in self.sources if item["id"] == revision_id), None)
        return row.get("spec") or {} if row else {}

    def _refresh(self) -> None:
        left, right = self._spec(self.left), self._spec(self.right)
        self.table.setRowCount(0)
        if not left or not right:
            return
        rows = diff_specs(left, right)
        for row in rows:
            index = self.table.rowCount()
            self.table.insertRow(index)
            self.table.setItem(index, 0, QTableWidgetItem(str(row["path"])))
            self.table.setItem(index, 1, QTableWidgetItem(str(row["before"])[:300]))
            self.table.setItem(index, 2, QTableWidgetItem(str(row["after"])[:300]))
        self.summary.setText(f"差异 {len(rows)} 处（左侧为基准，右侧为对照）")

    def _swap(self) -> None:
        left = self.left.currentIndex()
        self.left.setCurrentIndex(self.right.currentIndex())
        self.right.setCurrentIndex(left)
        self._refresh()
