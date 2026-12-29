"""Native-window submission dialog: the Qt side of the real production loop.

The dialog uses :class:`frreact_desktop.core.production_runner.NativeWindowRunner`
to submit a bounded native window from a project's registered frozen package,
shows the accepted clock and checkpoints while it runs, and offers pause/resume.
Scientific work is never simulated: the MPI/PhreeqcRM engine writes a real native
ledger and checkpoint chain in an isolated workspace.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Slot
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QPushButton, QSpinBox,
                               QVBoxLayout)

from ..core.native_queue import NativeQueue
from ..core.production_runner import (NativeWindowRunner, NativeWindowSpec,
                                      current_package, project_registration)


def project_package(manifest: dict) -> Path | None:
    """Resolve the registered frozen native package of a project."""
    package = (manifest.get("model") or {}).get("frozen_package")
    if package and (Path(package) / "package.json").is_file():
        return Path(package)
    storage = manifest.get("storage") or {}
    for key in ("a_package", "runtime"):
        candidate = storage.get(key)
        if key == "runtime" and candidate:
            candidate = Path(candidate) / "A0" / "package"
        if candidate and (Path(candidate) / "package.json").is_file():
            return Path(candidate)
    return None


class NativeQueueDialog(QDialog):
    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.queue = NativeQueue()
        self.setWindowTitle("原生计算队列")
        self.resize(820, 520)
        layout = QVBoxLayout(self)
        self.table = QPlainTextEdit()
        self.table.setReadOnly(True)
        layout.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        self.run_button = QPushButton("运行下一个")
        self.refresh_button = QPushButton("刷新")
        close = QPushButton("关闭")
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.refresh_button)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.run_button.clicked.connect(self._run_next)
        self.refresh_button.clicked.connect(self._refresh)
        close.clicked.connect(self.accept)
        self._refresh()

    def _refresh(self) -> None:
        items = self.queue.list()
        self.table.setPlainText(json.dumps(items, ensure_ascii=False, indent=2)
                                if items else "队列为空。可在“计算 → 原生窗口”中加入任务。")

    def _run_next(self) -> None:
        item = self.queue.next_queued()
        if item is None:
            QMessageBox.information(self, "队列", "没有等待运行的任务。")
            return
        runner = NativeWindowRunner(self.context.catalog)
        spec = __import__("frreact_desktop.core.native_queue", fromlist=["spec_from_dict"]).spec_from_dict(item["spec"])
        self.queue.update(item["id"], status="running")
        result = runner.submit(spec, publish=True)
        state = (result.get("progress") or {}).get("state", "")
        status = ("completed" if result.get("ok") and state == "completed"
                  else "paused" if result.get("ok") else "failed")
        row = self.context.catalog.get_run(result.get("run_id") or "")
        self.queue.update(item["id"], status=status,
                          run_id=result.get("run_id") or "",
                          workspace=(row["output_dir"] if row else ""))
        detail = "\n".join(result.get("problems", [])) or (
            f"接受 {result.get('accepted_s')} s · 运行 {result.get('run_id')}")
        QMessageBox.information(self, "原生计算队列", f"{item['id']}：{status}\n{detail}")
        self._refresh()
        self.context.changed()


class _WindowWorker(QThread):
    def __init__(self, runner: NativeWindowRunner, spec: NativeWindowSpec, parent):
        super().__init__(parent)
        self.runner = runner
        self.spec = spec
        self.result: dict = {}

    def run(self) -> None:  # noqa: D401 - Qt thread entry
        try:
            self.result = self.runner.submit(self.spec, publish=True)
        except Exception as exc:
            self.result = {"ok": False, "message": f"{type(exc).__name__}: {exc}"}


class NativeWindowDialog(QDialog):
    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.setWindowTitle("原生窗口 · 真实计算验收")
        self.resize(760, 620)
        self.context = context
        self.runner = NativeWindowRunner(context.catalog)
        self.worker: _WindowWorker | None = None
        self.workspace: Path | None = None

        layout = QVBoxLayout(self)

        form = QFormLayout()
        self.project = QComboBox()
        for row in context.catalog.list_projects():
            if row["kind"] == "research":
                self.project.addItem(f"{row['title'] or row['name']}", row["id"])
        if context.current_project_id:
            index = self.project.findData(context.current_project_id)
            if index >= 0:
                self.project.setCurrentIndex(index)
        self.package = QComboBox()
        self.package.setEditable(True)
        self.package.setInsertPolicy(QComboBox.NoInsert)
        self.browse_package = QPushButton("浏览包…")
        self.browse_package.clicked.connect(self._browse_package)
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.1, 3600.0)
        self.duration.setDecimals(1)
        self.duration.setValue(3.2)
        self.duration.setSuffix(" s")
        self.max_step = QDoubleSpinBox()
        self.max_step.setRange(0.1, 120.0)
        self.max_step.setDecimals(2)
        self.max_step.setValue(0.8)
        self.max_step.setSuffix(" s")
        self.initial_step = QDoubleSpinBox()
        self.initial_step.setRange(0.05, 120.0)
        self.initial_step.setDecimals(2)
        self.initial_step.setValue(0.8)
        self.initial_step.setSuffix(" s")
        self.stop_after = QSpinBox()
        self.stop_after.setRange(1, 10000)
        self.stop_after.setValue(1)
        self.stop_after.setToolTip("接受多少步后暂停（用于验收暂停/恢复）")
        self.title = QLineEdit("A0 隔离原生验收窗口")
        form.addRow("项目", self.project)
        package_row = QHBoxLayout()
        package_row.addWidget(self.package, 1)
        package_row.addWidget(self.browse_package)
        form.addRow("原生冻结包", package_row)
        form.addRow("窗口时长", self.duration)
        form.addRow("最大耦合步", self.max_step)
        form.addRow("初始耦合步", self.initial_step)
        form.addRow("接受步后暂停", self.stop_after)
        form.addRow("标题", self.title)
        layout.addLayout(form)

        self.env_label = QLabel()
        self.env_label.setWordWrap(True)
        layout.addWidget(self.env_label)
        self.status = QLabel("状态：未提交")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        layout.addWidget(self.log, 1)

        buttons = QHBoxLayout()
        self.submit_button = QPushButton("提交原生窗口")
        self.queue_button = QPushButton("加入队列")
        self.pause_button = QPushButton("暂停")
        self.resume_button = QPushButton("恢复")
        self.pause_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        close = QPushButton("关闭")
        buttons.addWidget(self.submit_button)
        buttons.addWidget(self.queue_button)
        buttons.addWidget(self.pause_button)
        buttons.addWidget(self.resume_button)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout.addLayout(buttons)

        self.submit_button.clicked.connect(self._submit)
        self.queue_button.clicked.connect(self._enqueue)
        self.pause_button.clicked.connect(self._pause)
        self.resume_button.clicked.connect(self._resume)
        close.clicked.connect(self.reject)
        self.project.currentIndexChanged.connect(self._refresh_package)
        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self._poll)
        self._refresh_package()
        probe = NativeWindowRunner.probe_environment()
        self.env_label.setText(
            "环境：" + ("就绪" if probe["ready"] else "未就绪")
            + f" · mpiexec={probe['mpi_launcher'] or '缺失'} · 核心={probe['assigned_cores']}"
            + f" · 30 ranks · 地球化学={'通过' if probe['geochemistry'] else '失败'}"
            + (f"（{probe['geochemistry_error']}）" if probe["geochemistry_error"] else ""))

    # ------------------------------------------------------------------ helpers
    def _project_id(self) -> str:
        return str(self.project.currentData() or "")

    def _refresh_package(self) -> None:
        self.package.clear()
        self.package.setEditable(True)
        self.browse_package.setEnabled(True)
        self.queue_button.setEnabled(True)
        try:
            manifest = project_registration(self.context.catalog.get_project(self._project_id()))
            structure = (manifest.get("storage") or {}).get("current_structure")
            if structure:
                self.package.setEditable(False)
                self.browse_package.setEnabled(False)
                self.package.addItem(str(current_package(structure)))
                self.submit_button.setEnabled(True)
                return
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            self.package.addItem(str(exc))
            self.submit_button.setEnabled(False)
            self.queue_button.setEnabled(False)
            return

        package = project_package(manifest)
        if package is not None:
            self.package.addItem(str(package))
        from ..core.a0_builder import BUILD_ROOT
        recent = sorted(BUILD_ROOT.glob("*/package")) if BUILD_ROOT.is_dir() else []
        for built in reversed(recent[-8:]):
            note = "（本次会话构建包）" if built == recent[-1] else ""
            self.package.addItem(f"构建包：{built.parent.name}{note}", str(built))
        if self.package.count() == 0:
            self.package.addItem("未找到冻结包或构建包（可先「构建 A0 原生包」）")
            self.submit_button.setEnabled(False)
        else:
            self.submit_button.setEnabled(True)

    def _browse_package(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        path = QFileDialog.getExistingDirectory(self, "选择原生冻结包目录", str(self.package.currentText() or ""))
        if path:
            self.package.setCurrentText(path)

    def _spec(self) -> NativeWindowSpec:
        package_text = self.package.currentText()
        if package_text == self.package.itemText(self.package.currentIndex()):
            package_text = str(self.package.currentData() or package_text)
        return NativeWindowSpec(
            project_id=self._project_id(), package=Path(package_text),
            duration_s=self.duration.value(), max_step_s=self.max_step.value(),
            initial_step_s=self.initial_step.value(), min_step_s=0.1,
            stop_after_accepted=self.stop_after.value(), title=self.title.text().strip())

    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)

    # ------------------------------------------------------------------ actions
    def _submit(self) -> None:
        if self.worker is not None:
            return
        spec = self._spec()
        problems = self.runner.validate(spec)
        if problems:
            QMessageBox.warning(self, "无法提交", "\n".join(problems))
            return
        self.status.setText("状态：已提交，等待原生接受步…")
        self._log(f"提交 {spec.project_id} · {spec.package} · 窗口 {spec.duration_s} s")
        self.workspace = None
        self._start_worker(spec)

    def _enqueue(self) -> None:
        spec = self._spec()
        problems = self.runner.validate(spec)
        if problems:
            QMessageBox.warning(self, "无法加入队列", "\n".join(problems))
            return
        item = NativeQueue().add(spec, note=self.title.text().strip())
        self._log(f"已加入原生队列：{item['id']} · {spec.project_id} · {spec.duration_s:g} s")
        self.status.setText(f"状态：已加入队列（{item['id']}）")

    def _pause(self) -> None:
        result = self.runner.pause()
        self.status.setText("状态：发送暂停信号…" if result.get("ok") else "状态：没有可暂停的窗口")

    def _resume(self) -> None:
        if self.worker is not None or not self.workspace:
            return
        spec = self._spec()
        spec.workspace = self.workspace
        self._log("恢复：从原生检查点继续同一计划")
        self._start_worker(spec)

    def _start_worker(self, spec: NativeWindowSpec) -> None:
        self.submit_button.setEnabled(False)
        self.pause_button.setEnabled(True)
        self.resume_button.setEnabled(False)
        self.project.setEnabled(False)
        self.worker = _WindowWorker(self.runner, spec, self)
        self.worker.finished.connect(self._finished)
        self.worker.start()
        self.timer.start()

    def reject(self) -> None:
        if self.worker is not None:
            from .language import tr
            self._log(tr("请先暂停原生窗口或等待运行结束。"))
            return
        super().reject()

    @Slot()
    def _finished(self) -> None:
        result = self.worker.result
        self.worker.deleteLater()
        self.worker = None
        self.timer.stop()
        self.project.setEnabled(True)
        self.submit_button.setEnabled(True)
        self.pause_button.setEnabled(False)
        progress = result.get("progress") or {}
        self.status.setText(
            "状态：" + ("通过" if result.get("ok") else "失败")
            + f" · {progress.get('state')} · 接受 {result.get('accepted_s')} s"
            + (f" · {result.get('run_id')}" if result.get("run_id") else ""))
        if result.get("run_id"):
            row = self.context.catalog.get_run(result["run_id"])
            if row:
                self.workspace = Path(row["output_dir"])
        published = result.get("publish") or {}
        if published.get("ok"):
            self.status.setText(self.status.text()
                                + f" · 已发布 {published.get('variables')} 个变量"
                                + f"（{published.get('field_set_id')}）")
        self._log(json.dumps(result, ensure_ascii=False)[:2000])
        self.workspace = Path(self.workspace or "") if self.workspace else None
        self.resume_button.setEnabled(bool(self.workspace))
        self.context.changed()

    def _poll(self) -> None:
        if self.worker and self.worker.isRunning():
            row_id = self.runner._run_id
            row = self.context.catalog.get_run(row_id) if row_id else None
            if row:
                self.workspace = Path(row["output_dir"])
                summary = self.runner.read_summary(self.workspace)
                progress = summary["progress"]
                self.status.setText(
                    f"状态：{progress.get('state', '…')} · 接受 {progress.get('accepted_clock_s', 0)} s"
                    f" · 步数 {summary['accepted_steps']} · 头 {summary['checkpoint'][:12]}")
