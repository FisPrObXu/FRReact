"""Template Manager: list, inspect and delete model/analysis/3D view templates."""
from __future__ import annotations

import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ..core.model_copy import (TEMPLATE_KINDS, apply_template_payload, merge_revision_meta,
                               target_snapshot)


class TemplateManagerPage(QWidget):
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
        title = QLabel("模板管理 · 模型 / 分析 / 三维视图")
        title.setStyleSheet("font-size:16px; font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        self.filter = QComboBox()
        self.filter.addItem("全部类型", "")
        for kind, info in TEMPLATE_KINDS.items():
            self.filter.addItem(info["label"], kind)
        self.apply_button = QPushButton("应用到其他项目…")
        self.refresh_button = QPushButton("刷新")
        self.delete_button = QPushButton("删除所选模板")
        header.addWidget(self.filter)
        header.addWidget(self.apply_button)
        header.addWidget(self.refresh_button)
        header.addWidget(self.delete_button)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Horizontal)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["类型", "名称", "更新时间", "摘要"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        splitter.addWidget(self.table)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setPlaceholderText("选择模板查看内容。")
        splitter.addWidget(self.detail)
        splitter.setSizes([720, 420])
        layout.addWidget(splitter, 1)


        self.refresh_button.clicked.connect(self.refresh)
        self.delete_button.clicked.connect(self._delete)
        self.apply_button.clicked.connect(self._apply_template)
        self.filter.currentIndexChanged.connect(self.refresh)
        self.table.itemSelectionChanged.connect(self._show_detail)

    def refresh(self) -> None:
        rows = self.context.catalog.list_templates()
        kind_filter = str(self.filter.currentData() or "")
        if kind_filter:
            rows = [row for row in rows if row["kind"] == kind_filter]
        self._rows = [dict(row) for row in rows]
        self.table.setRowCount(0)
        for row in rows:
            index = self.table.rowCount()
            self.table.insertRow(index)
            kind_label = TEMPLATE_KINDS.get(row["kind"], {}).get("label", row["kind"])
            item = QTableWidgetItem(kind_label)
            item.setData(Qt.UserRole, row["id"])
            self.table.setItem(index, 0, item)
            self.table.setItem(index, 1, QTableWidgetItem(row["title"] or row["name"]))
            self.table.setItem(index, 2, QTableWidgetItem(str(row["updated"] or "")))
            try:
                payload = json.loads(row["payload_json"] or "{}")
                summary = ", ".join(list(payload.keys())[:6])
            except ValueError:
                summary = ""
            self.table.setItem(index, 3, QTableWidgetItem(summary))
        self.detail.clear()

    def _selected_id(self) -> str:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return ""
        item = self.table.item(rows[0].row(), 0)
        return str(item.data(Qt.UserRole)) if item else ""

    def _show_detail(self) -> None:
        template_id = self._selected_id()
        if not template_id:
            return
        rows = self.context.catalog.query("SELECT * FROM templates WHERE id=?", (template_id,))
        if not rows:
            return
        payload = rows[0]["payload_json"] or "{}"
        try:
            payload = json.dumps(json.loads(payload), ensure_ascii=False, indent=2)
        except ValueError:
            pass
        self.detail.setPlainText(payload[:12000])

    def _delete(self) -> None:
        template_id = self._selected_id()
        if not template_id:
            return
        answer = QMessageBox.question(self, "删除模板", "确定删除所选模板？（不影响运行与结果）")
        if answer != QMessageBox.Yes:
            return
        self.context.catalog.execute("DELETE FROM templates WHERE id=?", (template_id,))
        self.context.audit("delete_template", "template", template_id)
        self.context.changed()
        self.refresh()

    def _apply_template(self) -> None:
        from PySide6.QtWidgets import QMessageBox
        from .model_windows import OpenModelDialog

        template_id = self._selected_id()
        if not template_id:
            QMessageBox.information(self, "应用模板", "请先选择一个模板。")
            return
        row = self.context.catalog.query("SELECT * FROM templates WHERE id=?", (template_id,))
        if not row:
            return
        template = dict(row[0])
        try:
            payload = json.loads(template["payload_json"] or "{}")
        except ValueError:
            QMessageBox.warning(self, "模板无效", "模板内容不是有效 JSON。")
            return
        dialog = OpenModelDialog(self.context, self)
        if not dialog.exec():
            return
        project_id, revision_id = dialog.selection()
        if not project_id:
            return
        snapshot = target_snapshot(self.context.catalog, project_id)
        base_spec = (self.context.project_service.model_spec(revision_id)
                     if revision_id else snapshot["spec"])
        merged = apply_template_payload(base_spec or snapshot["spec"], payload)
        merged.pop("_template_notes", None)
        kind_label = TEMPLATE_KINDS.get(template["kind"], {}).get(
            "label", template["kind"])
        note = f"{kind_label}《{template['title'] or template['name']}》应用"
        revision = self.context.project_service.create_revision(
            project_id, snapshot["model_id"], merged, note=note)
        merge_revision_meta(self.context.catalog, revision.id, {
            "model_template": {"template_id": template["id"], "kind": template["kind"],
                               "title": template["title"] or template["name"]}})
        self.context.notify(f"模板已应用到 {project_id}，生成版本 {revision.name}")
        self.context.changed()
        self.refresh()
