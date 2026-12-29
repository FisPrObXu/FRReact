"""Qt front-end for the experimental generic A0 builder.

The dialog deliberately keeps the template/label separation explicit: the
template package supplies the class-level physics (materials, minerals, fluids,
hydraulics) while the A-end label volume only supplies spatial distribution.
Users see the preflight checks, the exact build log and the resulting package
path; nothing is silently invented for missing sample parameters.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QThread, Slot
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
    QSpinBox, QVBoxLayout,
)

from ..core.a0_builder import (
    BUILD_ROOT, DEFAULT_TEMPLATE, ROOT, A0BuildSpec, build, probe,
)


class _BuildWorker(QThread):
    def __init__(self, spec: A0BuildSpec, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.result = {}

    def run(self) -> None:  # noqa: D401
        try:
            self.result = build(self.spec)
        except Exception as exc:  # noqa: BLE001
            self.result = {"ok": False, "message": str(exc)}


class A0BuildDialog(QDialog):
    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self._worker: _BuildWorker | None = None
        self._destination = ""
        self.setWindowTitle("构建 A0 原生包（实验性）")
        self.resize(940, 720)
        layout = QVBoxLayout(self)


        form_box = QGroupBox("输入")
        form = QFormLayout(form_box)
        self.project = QComboBox()
        for row in context.catalog.list_projects():
            self.project.addItem(row["name"], row["id"])
        form.addRow("项目", self.project)

        self.template = _path_row(self, DEFAULT_TEMPLATE, directory=True)
        form.addRow("模板包", self.template)
        self.labels = _path_row(self, "", directory=False)
        form.addRow("A 端标签体积", self.labels)
        self.frame = _path_row(self, "", directory=False)
        form.addRow("CT 坐标文件", self.frame)
        self.shape = QHBoxLayout()
        self.nz, self.ny, self.nx = QSpinBox(), QSpinBox(), QSpinBox()
        for spin in (self.nz, self.ny, self.nx):
            spin.setRange(1, 4096); spin.setValue(300)
            self.shape.addWidget(spin)
        form.addRow("标签形状 Z/Y/X", self.shape)
        self.note = QLineEdit()
        form.addRow("备注", self.note)
        layout.addWidget(form_box)

        buttons = QHBoxLayout()
        self.probe_button = QPushButton("预检")
        self.build_button = QPushButton("开始构建")
        self.open_button = QPushButton("打开结果目录")
        self.open_button.setEnabled(False)
        close = QPushButton("关闭")
        buttons.addWidget(self.probe_button); buttons.addWidget(self.build_button)
        buttons.addWidget(self.open_button); buttons.addStretch(1); buttons.addWidget(close)
        layout.addLayout(buttons)

        self.status = QLabel("尚未预检")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)
        layout.addWidget(self.log, 1)

        self.probe_button.clicked.connect(self._probe)
        self.build_button.clicked.connect(self._build)
        self.open_button.clicked.connect(self._open)
        close.clicked.connect(self.reject)
        self.project.currentIndexChanged.connect(self._select_project_inputs)
        index = self.project.findData(context.current_project_id)
        if index >= 0 and index != self.project.currentIndex():
            self.project.setCurrentIndex(index)
        else:
            self._select_project_inputs()

    # ------------------------------------------------------------------ helpers
    def _select_project_inputs(self) -> None:
        project_id = str(self.project.currentData() or "")
        revision = self.context.project_service.latest_revision(project_id)
        spec = revision["spec"] if revision else {}
        template = spec.get("a0_parameter_input")
        if template:
            self.template.edit.setText(str(ROOT / template))
        else:
            self.template.edit.clear()
        geometry = spec.get("geometry_revision") or {}
        labels = geometry.get("label_file")
        project = self.context.catalog.get_project(project_id)
        if not labels and template and project:
            registration_file = Path(project["store_path"])/"project.json"
            if registration_file.is_file():
                registration = json.loads(registration_file.read_bytes())
                backing = registration.get("storage", {}).get("project_path")
                if backing:
                    source = Path(backing)
                    receipt = json.loads((source/"input/import_receipt.json").read_bytes())
                    labels = source/receipt["a_package_root"]/"arrays/rock_phase_labels.uint8.raw"
        self.labels.edit.setText(str(ROOT / labels) if labels else "")
        frame = geometry.get("coordinate_frame")
        self.frame.edit.setText(str(ROOT / frame) if frame else "")
        shape = (spec.get("ct_source") or {}).get("native_shape_zyx", (300, 300, 300))
        for spin, size in zip((self.nz, self.ny, self.nx), shape, strict=True):
            spin.setValue(size)
        self._probe()

    def _spec(self) -> A0BuildSpec:
        project_id = str(self.project.currentData() or self.project.currentText() or "unregistered")
        frame = self.frame.edit.text().strip()
        return A0BuildSpec(
            project_id=project_id,
            template_package=Path(self.template.edit.text().strip()),
            labels=Path(self.labels.edit.text().strip()),
            shape_zyx=(self.nz.value(), self.ny.value(), self.nx.value()),
            label=self.note.text().strip(), coordinate_frame=Path(frame) if frame else None)

    def _probe(self) -> None:
        audit = probe(self._spec())
        self.log.setPlainText("\n".join(audit.get("problems") or ["预检通过。"]))
        self.status.setText(f"预检：{'通过' if audit['ok'] else '未通过'} · 目的：{audit['destination']}")
        self.build_button.setEnabled(self._worker is None and bool(audit["ok"]))
        return audit

    def _build(self) -> None:
        if self._worker is not None:
            return
        spec = self._spec()
        audit = self._probe()
        if not audit["ok"]:
            return
        if QMessageBox.question(self, "确认构建",
                                "将执行原生预平衡和冷读回。继续？") != QMessageBox.Yes:
            return
        self.build_button.setEnabled(False)
        self.status.setText("构建中…")
        self.log.setPlainText("已启动构建，日志会追加到 build.log。")
        self._worker = _BuildWorker(spec, self)
        self._worker.finished.connect(self._done)
        self._worker.start()

    def reject(self) -> None:
        if self._worker is not None:
            from .language import tr
            self.status.setText(tr("请等待构建完成后再关闭。"))
            return
        super().reject()

    @Slot()
    def _done(self) -> None:
        result = self._worker.result
        self._worker.deleteLater()
        self._worker = None
        self.build_button.setEnabled(True)
        progress = result.get("progress") or {}
        self._destination = str(progress.get("destination") or "")
        self.open_button.setEnabled(bool(self._destination))
        self.status.setText(f"构建结果：{progress.get('state', 'unknown')} · {self._destination}")
        tail = progress.get("log_tail") or result.get("message") or ""
        self.log.setPlainText(tail[-4000:])
        self.context.notify("A0 构建完成" if result.get("ok") else "A0 构建失败（见日志）")
        self.context.changed()

    def _open(self) -> None:
        if not self._destination:
            return
        QMessageBox.information(self, "结果目录", self._destination)


def _path_row(dialog, initial, *, directory: bool) -> QHBoxLayout:
    row = QHBoxLayout()
    edit = QLineEdit(str(initial or ""))
    button = QPushButton("选择…")

    def choose() -> None:
        if directory:
            path = QFileDialog.getExistingDirectory(dialog, "选择目录", edit.text() or str(BUILD_ROOT))
        else:
            path, _ = QFileDialog.getOpenFileName(dialog, "选择文件", edit.text() or str(BUILD_ROOT))
        if path:
            edit.setText(path)

    button.clicked.connect(choose)
    row.addWidget(edit, 1); row.addWidget(button)
    row.edit = edit  # type: ignore[attr-defined]
    return row
