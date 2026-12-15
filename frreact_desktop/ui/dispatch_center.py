"""Dispatch ticket queue: validate tickets and build operator-only plans."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QPlainTextEdit, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)


class DispatchCenterPage(QWidget):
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
        title = QLabel("调度工单 · 校验与人工执行计划")
        title.setStyleSheet("font-size:16px; font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        self.refresh_button = QPushButton("刷新")
        self.validate_button = QPushButton("校验所选工单")
        self.plan_button = QPushButton("生成执行计划")
        self.shadow_button = QPushButton("影子消费计划")
        header.addWidget(self.refresh_button)
        header.addWidget(self.validate_button)
        header.addWidget(self.plan_button)
        header.addWidget(self.shadow_button)
        layout.addLayout(header)
        self.summary = QLabel("")
        self.summary.setStyleSheet("color:#4a5568;")
        layout.addWidget(self.summary)

        splitter = QSplitter(Qt.Horizontal)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["工单", "运行", "身份", "创建时间", "校验"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        splitter.addWidget(self.table)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setPlaceholderText("选择工单查看内容与校验结果。")
        splitter.addWidget(self.detail)
        splitter.setSizes([760, 460])
        layout.addWidget(splitter, 1)

        self.refresh_button.clicked.connect(self.refresh)
        self.validate_button.clicked.connect(self._validate)
        self.plan_button.clicked.connect(self._build_plan)
        self.shadow_button.clicked.connect(self._shadow_consume)
        self.table.itemSelectionChanged.connect(self._show_detail)

    def refresh(self) -> None:
        tickets = self.context.production_consumer.list_tickets()
        self.table.setRowCount(0)
        for path in tickets:
            validation = self.context.production_consumer.validate(path)
            index = self.table.rowCount()
            self.table.insertRow(index)
            name = QTableWidgetItem(path.name)
            name.setData(Qt.UserRole, str(path))
            self.table.setItem(index, 0, name)
            self.table.setItem(index, 1, QTableWidgetItem(validation.run_id))
            self.table.setItem(index, 2, QTableWidgetItem(
                validation.identity_hash[:16] + ("…" if validation.identity_hash else "")))
            payload = validation.payload or {}
            self.table.setItem(index, 3, QTableWidgetItem(str(payload.get("created") or "")))
            item = QTableWidgetItem("有效" if validation.ok else "无效")
            from PySide6.QtGui import QColor
            item.setForeground(QColor("#2f855a" if validation.ok else "#c53030"))
            if not validation.ok:
                item.setToolTip("；".join(validation.reasons))
            self.table.setItem(index, 4, item)
        summary = self.context.production_consumer.summary()
        shadow = self.context.production_consumer.shadow_summary()
        self.summary.setText(
            f"工单 {summary['tickets']} 个 · 有效 {summary['valid']} · "
            f"无效 {summary['invalid']} · 已生成计划 {summary['plans']} · "
            f"影子回执 {shadow['receipts']}（ready {shadow['ready']} / blocked {shadow['blocked']}）")
        if not tickets:
            self.detail.setPlainText("尚无调度工单。请在计算管理器中对 QUEUED 的正式项目运行生成工单。")

    def _selected(self) -> str:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return ""
        item = self.table.item(rows[0].row(), 0)
        return str(item.data(Qt.UserRole)) if item else ""

    def _show_detail(self) -> None:
        path = self._selected()
        if not path:
            return
        validation = self.context.production_consumer.validate(path)
        payload = json.dumps(validation.payload, ensure_ascii=False, indent=2)
        lines = [validation.summary(), ""]
        lines.extend(f"✗ {reason}" for reason in validation.reasons)
        lines.extend(f"! {warning}" for warning in validation.warnings)
        lines.extend(["", payload])
        self.detail.setPlainText("\n".join(lines)[:20000])

    def _validate(self) -> None:
        path = self._selected()
        if not path:
            QMessageBox.information(self, "未选择", "请先选择工单。")
            return
        validation = self.context.production_consumer.validate(path)
        QMessageBox.information(self, "工单校验", validation.summary()
                                + ("\n\n" + "\n".join(validation.reasons)
                                   if validation.reasons else ""))
        self.refresh()

    def _build_plan(self) -> None:
        path = self._selected()
        if not path:
            return
        ok, plan_path, plan = self.context.production_consumer.build_plan(path)
        self.refresh()
        if ok:
            QMessageBox.information(
                self, "执行计划已生成",
                f"计划文件：{plan_path}\n\n"
                "计划中 execute=false、operator_only=true；\n"
                "正式提交必须由生产调度器/值班人员执行。")
        else:
            QMessageBox.warning(
                self, "工单无效，已生成核对计划",
                f"计划文件：{plan_path}\n\n" + "\n".join(plan["validation"]["reasons"][:5]))
        self.detail.setPlainText(json.dumps(plan, ensure_ascii=False, indent=2)[:20000])

    def _shadow_consume(self) -> None:
        plans = sorted(self.context.production_consumer.plans_dir.glob("plan_*.json"))
        if not plans:
            QMessageBox.information(self, "暂无计划", "请先生成执行计划，再影子消费。")
            return
        answer = QMessageBox.question(
            self, "影子消费计划",
            f"将对 {len(plans)} 个执行计划做校验并写回执。\n\n"
            "此操作不会执行任何生产计算，也不会改变运行状态；计划中的 execute 必须为 false。\n"
            "继续？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        receipts = [self.context.production_consumer.shadow_consume(path) for path in plans]
        ready = sum(1 for item in receipts if item["decision"] == "ready")
        blocked = [item for item in receipts if item["decision"] != "ready"]
        lines = [f"影子消费 {len(receipts)} 个计划：ready {ready} · blocked {len(blocked)}", ""]
        for item in receipts:
            lines.append(f"{item['decision']}: {item['run_id']} <- {item['plan']}")
            lines.extend(f"  ✗ {reason}" for reason in item["reasons"][:3])
        lines.append("")
        lines.append("回执目录：" + str(
            self.context.production_consumer.plans_dir / "shadow_receipts"))
        self.detail.setPlainText("\n".join(lines)[:20000])
        self.refresh()
        QMessageBox.information(
            self, "影子消费完成",
            f"ready {ready} · blocked {len(blocked)}\n\n"
            "未执行生产计算，运行状态未改变。\n"
            "正式提交仍需生产调度器/值班人员完成。")
