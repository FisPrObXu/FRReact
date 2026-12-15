"""Cross-project model-parameter copy wizard (Qt).

Four guided pages: source revision → target project → tabs & class mapping →
compatibility/preview/execute.  All safety classes from ``core.model_copy`` are
shown explicitly; geometry and native identity are never copied, mineral
inventories are marked as recompute, and material rows require an explicit
class mapping before copying.
"""
from __future__ import annotations

import json
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWizard, QWizardPage,
)

from ..core.model_copy import (
    BLOCKED, CLASS_LABELS, DIRECT, MAPPING, RECOMPUTE, TAB_LABELS, classify,
    copy_revision, evaluate, list_copy_sources, target_snapshot,
)


class _Page1Source(QWizardPage):
    def __init__(self, wizard: "ModelCopyWizard"):
        super().__init__()
        self.wizard = wizard
        self.setTitle("第 1 步：选择来源")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.source = QComboBox()
        self.source.setMinimumWidth(560)
        form.addRow("来源模型版本", self.source)
        layout.addLayout(form)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        layout.addStretch(1)
        self.source.currentIndexChanged.connect(self._changed)

    def _sources(self) -> list[dict[str, Any]]:
        return self.wizard.sources

    def _changed(self) -> None:
        row = self._sources()[max(0, self.source.currentIndex())] if self._sources() else None
        if row:
            self.summary.setText(
                f"项目：{row['project_title']}（{row['project_name']}）\n"
                f"模型：{row['model_id']} · 版本 {row['name']} · {row['title']}")
        self.wizard.source_row = row
        self.completeChanged.emit()

    def initializePage(self) -> None:
        self.wizard.source_row = None
        self.source.blockSignals(True)
        self.source.clear()
        for row in self._sources():
            self.source.addItem(
                f"{row['project_title']} · {row['name']} · {row['title'][:60]}", row["id"])
        self.source.blockSignals(False)
        if self.source.count():
            index = self.source.findData(self.wizard.default_source_revision)
            self.source.setCurrentIndex(index if index >= 0 else 0)
            self._changed()

    def isComplete(self) -> bool:
        return bool(self.wizard.source_row)


class _Page2Target(QWizardPage):
    def __init__(self, wizard: "ModelCopyWizard"):
        super().__init__()
        self.wizard = wizard
        self.setTitle("第 2 步：选择目标")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.project = QComboBox()
        self.project.setMinimumWidth(360)
        form.addRow("目标项目", self.project)
        layout.addLayout(form)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        layout.addStretch(1)
        self.project.currentIndexChanged.connect(self._changed)

    def _changed(self) -> None:
        project_id = str(self.project.currentData() or "")
        if not project_id:
            self.summary.setText("请选择目标项目。")
            return
        snapshot = target_snapshot(self.wizard.context.catalog, project_id)
        self.wizard.target = {"project_id": project_id, **snapshot}
        self.summary.setText(
            f"目标模型：{snapshot['model_id']}\n"
            f"目标最新版本：{snapshot['revision_name'] or '（尚无版本，将新建模型草案）'}\n"
            "")
        self.completeChanged.emit()

    def initializePage(self) -> None:
        self.project.blockSignals(True)
        self.project.clear()
        for row in self.wizard.context.catalog.list_projects():
            self.project.addItem(f"{row['title'] or row['name']}（{row['name']}）", row["id"])
            if row["id"] == self.wizard.default_target_project:
                self.project.setCurrentIndex(self.project.count() - 1)
        self.project.blockSignals(False)
        self._changed()

    def isComplete(self) -> bool:
        return bool(self.wizard.target and self.wizard.target.get("project_id"))


class _Page3Scope(QWizardPage):
    def __init__(self, wizard: "ModelCopyWizard"):
        super().__init__()
        self.wizard = wizard
        self.setTitle("第 3 步：选择复制范围和类别映射")
        layout = QVBoxLayout(self)
        self.tabs = {}
        for key, label in TAB_LABELS.items():
            box = QCheckBox(label)
            box.setChecked(key in ("fluids", "reservoir", "mpi"))
            box.toggled.connect(self._tabs_changed)
            self.tabs[key] = box
            layout.addWidget(box)
        self.mapping_label = QLabel("类别映射")
        self.mapping_table = QTableWidget(0, 3)
        self.mapping_table.setHorizontalHeaderLabels(["源类别", "源名称", "目标类别"])
        self.mapping_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.mapping_label, 1)
        layout.addWidget(self.mapping_table, 4)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#718096;")
        layout.addWidget(self.hint)

    def _tabs_changed(self) -> None:
        self._refresh_mapping()
        self.completeChanged.emit()

    def _source_spec(self) -> dict[str, Any]:
        return (self.wizard.source_row or {}).get("spec") or {}

    def _target_spec(self) -> dict[str, Any]:
        return (self.wizard.target or {}).get("spec") or {}

    def _refresh_mapping(self) -> None:
        materials = self._source_spec().get("materials") or []
        target_materials = {str(row.get("label")): str(row.get("name") or "")
                            for row in self._target_spec().get("materials") or []}
        visible = self.tabs["materials"].isChecked()
        self.mapping_label.setVisible(visible)
        self.mapping_table.setVisible(visible)
        if not visible:
            return
        self.mapping_table.setRowCount(0)
        for row in materials:
            index = self.mapping_table.rowCount()
            self.mapping_table.insertRow(index)
            label = str(row.get("label"))
            self.mapping_table.setItem(index, 0, QTableWidgetItem(label))
            self.mapping_table.setItem(index, 1, QTableWidgetItem(str(row.get("name") or "")))
            combo = QComboBox()
            combo.addItem("（不复制该类别）", "")
            for target_label, target_name in sorted(target_materials.items(), key=lambda kv: kv[0]):
                combo.addItem(f"{target_label} · {target_name}", target_label)
            self.mapping_table.setCellWidget(index, 2, combo)
        self.hint.setText(
            f"源类别 {len(materials)} 个，目标类别 {len(target_materials)} 个；"
            "")

    def initializePage(self) -> None:
        self._refresh_mapping()
        self.completeChanged.emit()

    def selected_tabs(self) -> list[str]:
        return [key for key, box in self.tabs.items() if box.isChecked()]

    def mapping(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for row in range(self.mapping_table.rowCount()):
            label = self.mapping_table.item(row, 0).text()
            combo = self.mapping_table.cellWidget(row, 2)
            target = str(combo.currentData() or "") if combo else ""
            if target:
                result[label] = target
        return result

    def isComplete(self) -> bool:
        return bool(self.selected_tabs())


class _Page4Compatibility(QWizardPage):
    def __init__(self, wizard: "ModelCopyWizard"):
        super().__init__()
        self.wizard = wizard
        self.setTitle("第 4 步：参数兼容性检查")
        layout = QVBoxLayout(self)
        self.counts = QLabel()
        self.counts.setWordWrap(True)
        layout.addWidget(self.counts)
        self.items = QTableWidget(0, 4)
        self.items.setHorizontalHeaderLabels(["标签页", "参数", "分类", "说明"])
        self.items.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.items, 1)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color:#c53030;")
        layout.addWidget(self.error)

    def initializePage(self) -> None:
        self.error.clear()
        self.items.setRowCount(0)
        scope = self.wizard.page(2)
        tabs = scope.selected_tabs()
        mapping = scope.mapping()
        try:
            result = evaluate((self.wizard.source_row or {}).get("spec") or {},
                              (self.wizard.target or {}).get("spec") or {},
                              tabs, material_mapping=mapping)
        except Exception as exc:  # noqa: BLE001
            self.wizard.pending = None
            self.error.setText(f"无法生成复制方案：{exc}")
            self.completeChanged.emit()
            return
        self.wizard.pending = {"tabs": tabs, "mapping": mapping, **result}
        report = result["report"]
        self.counts.setText(
            " · ".join(f"{CLASS_LABELS[key]} {report.class_counts.get(key, 0)}"
                       for key in (DIRECT, MAPPING, RECOMPUTE, BLOCKED)))
        for item in report.items:
            if item.tab not in tabs and item.classification != BLOCKED:
                continue
            index = self.items.rowCount()
            self.items.insertRow(index)
            self.items.setItem(index, 0, QTableWidgetItem(TAB_LABELS.get(item.tab, item.tab)))
            self.items.setItem(index, 1, QTableWidgetItem(item.path))
            self.items.setItem(index, 2, QTableWidgetItem(CLASS_LABELS[item.classification]))
            self.items.setItem(index, 3, QTableWidgetItem(item.note))
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        return bool(self.wizard.pending)


class _Page5Preview(QWizardPage):
    def __init__(self, wizard: "ModelCopyWizard"):
        super().__init__()
        self.wizard = wizard
        self.setTitle("第 5 步：复制预览")
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.diff = QTableWidget(0, 3)
        self.diff.setHorizontalHeaderLabels(["参数路径", "目标原值", "复制后"])
        self.diff.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.diff, 1)

    def initializePage(self) -> None:
        self.diff.setRowCount(0)
        if not self.wizard.pending:
            return
        source = self.wizard.source_row or {}
        target = (self.wizard.target or {}).get("project_id", "")
        self.summary.setText(
            f"来源：{source.get('project_title','')} · {source.get('name','')}\n"
            f"目标：{target}（生成新模型草案，不覆盖已有版本）\n"
            f"标签页：{', '.join(self.wizard.pending['tabs'])}")
        for row in self.wizard.pending["diff"]:
            index = self.diff.rowCount()
            self.diff.insertRow(index)
            self.diff.setItem(index, 0, QTableWidgetItem(str(row["path"])))
            self.diff.setItem(index, 1, QTableWidgetItem(str(row["before"])[:200]))
            self.diff.setItem(index, 2, QTableWidgetItem(str(row["after"])[:200]))
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        return bool(self.wizard.pending)


class _Page6Execute(QWizardPage):
    def __init__(self, wizard: "ModelCopyWizard"):
        super().__init__()
        self.wizard = wizard
        self.setTitle("第 6 步：执行复制")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.note = QLineEdit()
        self.note.setPlaceholderText("本次复制的说明（写入目标模型版本备注）")
        form.addRow("说明", self.note)
        self.confirm = QCheckBox("我确认类别映射与“按目标样品重新计算”的库存/几何处理")
        form.addRow("", self.confirm)
        layout.addLayout(form)
        self.execute_button = QPushButton("执行复制并生成目标草案")
        self.execute_button.clicked.connect(self._execute)
        layout.addWidget(self.execute_button)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color:#c53030;")
        layout.addWidget(self.error)
        self.status = QLabel("尚未执行复制。")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)

    def _execute(self) -> None:
        self.error.clear()
        if not self.confirm.isChecked():
            self.error.setText("请先勾选确认后再执行复制。")
            return
        if not self.wizard.pending:
            self.error.setText("兼容性/预览尚未生成，请返回上一步。")
            return
        try:
            self.wizard.result = copy_revision(
                self.wizard.context.catalog, self.wizard.source_row["id"],
                self.wizard.target["project_id"], self.wizard.pending["tabs"],
                material_mapping=self.wizard.pending["mapping"],
                note=self.note.text().strip(),
                user_confirm="在复制向导第 6 步确认")
        except Exception as exc:  # noqa: BLE001
            self.error.setText(f"复制失败：{exc}")
            self.wizard.result = None
            self.completeChanged.emit()
            return
        revision = self.wizard.result["revision"]
        self.status.setText(
            f"已生成目标模型草案：{revision.name}（{revision.id}）。\n"
            "下一步可查看来源追溯并打开目标模型进行预检/保存。")
        self.execute_button.setEnabled(False)
        self.wizard.context.notify(f"跨项目复制完成：目标版本 {revision.name}")
        self.wizard.context.changed()
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        return bool(self.wizard.result)


class _Page7Finish(QWizardPage):
    def __init__(self, wizard: "ModelCopyWizard"):
        super().__init__()
        self.wizard = wizard
        self.setTitle("第 7 步：保存与预检")
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.checks = QPlainTextEdit()
        self.checks.setReadOnly(True)
        layout.addWidget(self.checks, 1)
        self.open_button = QPushButton("在新窗口打开目标模型（进行预检/保存）")
        self.open_button.clicked.connect(self._open_target)
        layout.addWidget(self.open_button)

    def initializePage(self) -> None:
        if not self.wizard.result:
            self.summary.setText("复制尚未执行。")
            return
        revision = self.wizard.result["revision"]
        provenance = self.wizard.result["provenance"]
        self.summary.setText(
            f"目标版本：{revision.name} · 模型 {provenance['target_model']}\n"
            f"来源：{provenance.get('source_project','')} · "
            f"{provenance.get('source_revision_name','')}\n"
            f"类别映射：{json.dumps(provenance.get('material_mapping') or {}, ensure_ascii=False)}")
        lines = [
            f"复制标签页：{', '.join(provenance.get('tabs') or [])}",
            f"直接复制字段：{len(provenance.get('copied_fields') or [])} 项",
            f"必须重新计算：{len(provenance.get('recomputed') or [])} 项",
            f"禁止复制：{len(provenance.get('blocked') or [])} 项",
            f"操作时间：{provenance.get('created', '')}",
            "",
            "预检提示（完整预检请在打开的目标模型中执行）：",
        ]
        spec = self.wizard.result.get("new_spec") or {}
        try:
            from ..core.model_inputs import review_model_inputs
            from ..core.ct_archive import current_ct_spec
            issues = review_model_inputs(current_ct_spec(self.wizard.context.catalog, spec))
            lines += [f"- [{item.kind}] {item.message}" for item in issues[:20]] or ["- 未发现结构性缺项"]
        except Exception as exc:  # noqa: BLE001
            lines.append(f"- 预检辅助信息不可用：{exc}")
        self.checks.setPlainText("\n".join(lines))

    def _open_target(self) -> None:
        if not self.wizard.result:
            return
        manager = getattr(self.wizard.context, "model_windows", None)
        if manager is None:
            return
        provenance = self.wizard.result["provenance"]
        manager.open(provenance["target_project"], self.wizard.result["revision"].id)


class ModelCopyWizard(QWizard):
    def __init__(self, context, parent=None, *, default_target_project: str = "",
                 default_source_revision: str = ""):
        super().__init__(parent)
        self.context = context
        self.default_target_project = default_target_project
        self.default_source_revision = default_source_revision
        self.sources = list_copy_sources(context.catalog)
        self.source_row: dict[str, Any] | None = None
        self.target: dict[str, Any] | None = None
        self.pending: dict[str, Any] | None = None
        self.result: dict[str, Any] | None = None
        self.setWindowTitle("跨项目模型参数复制")
        self.resize(1000, 760)
        self.setWizardStyle(QWizard.ModernStyle)
        self.addPage(_Page1Source(self))
        self.addPage(_Page2Target(self))
        self.addPage(_Page3Scope(self))
        self.addPage(_Page4Compatibility(self))
        self.addPage(_Page5Preview(self))
        self.addPage(_Page6Execute(self))
        self.addPage(_Page7Finish(self))
        from PySide6.QtGui import QKeySequence, QShortcut
        shortcut = QShortcut(QKeySequence("F1"), self)
        shortcut.activated.connect(self._help)

    def _help(self) -> None:
        from .manual import ManualDialog
        ManualDialog(self, topic_id="model_windows").exec()

    def accept(self) -> None:
        super().accept()
