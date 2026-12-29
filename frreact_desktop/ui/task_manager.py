"""Task manager dock: background work, progress, logs, cancellation."""
from __future__ import annotations

from itertools import count
import time
import traceback
from typing import Any, Callable

from PySide6.QtCore import QThread, Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QProgressBar, QPushButton,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)


class Worker(QThread):
    progressed = Signal(str, int, str)

    def __init__(self, task_id, name, work, parent):
        super().__init__(parent)
        self.task_id = task_id
        self.name = name
        self.setObjectName(task_id)
        self._work = work
        self._cancel = False
        self.started_at = time.time()
        self.result = None
        self.error = ""

    def cancel(self) -> None:
        self._cancel = True

    @property
    def cancelled(self) -> bool:
        return self._cancel

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            def progress(percent: int, message: str = "") -> None:
                self.progressed.emit(self.task_id, int(percent), message)

            self.result = self._work(progress, lambda: self._cancel)
        except Exception as exc:  # noqa: BLE001 - surfaced in the task dock
            self.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"


class TaskManager(QWidget):
    """Bottom dock: tasks, progress, resources and logs."""

    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._workers: dict[str, Worker] = {}
        self._callbacks = {}
        self._serial = count()
        self._stopping = False
        self._rows: dict[str, int] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        toolbar = QHBoxLayout()
        self.resource_label = QLabel("资源：—")
        self.resource_label.setStyleSheet("color:#4a5568;")
        toolbar.addWidget(self.resource_label)
        self.cancel_button = QPushButton("取消所选任务")
        self.cancel_button.setEnabled(False)
        toolbar.addWidget(self.cancel_button)
        self.clear_button = QPushButton("清除已完成")
        toolbar.addWidget(self.clear_button)
        layout.addLayout(toolbar)

        splitter = QSplitter(Qt.Vertical)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["任务", "进度", "状态", "耗时"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.table.setColumnWidth(1, 220)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        splitter.addWidget(self.table)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(4000)
        splitter.addWidget(self.log)
        splitter.setSizes([180, 140])
        layout.addWidget(splitter, 1)

        self.cancel_button.clicked.connect(self._cancel_selected)
        self.clear_button.clicked.connect(self._clear_finished)
        self._timer = self.startTimer(1000)

    # ------------------------------------------------------------------ API
    def run(self, name: str, work: Callable, *, on_result: Callable | None = None,
            on_error: Callable | None = None, detail: str = "") -> str:
        if self._stopping:
            return ""
        task_id = f"task-{next(self._serial)}"
        worker = Worker(task_id, name, work, self)
        self._workers[task_id] = worker
        self._callbacks[task_id] = on_result, on_error
        row = self.table.rowCount()
        self.table.insertRow(row)
        self._rows[task_id] = row
        self.table.setItem(row, 0, QTableWidgetItem(name))
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(True)
        self.table.setCellWidget(row, 1, bar)
        self.table.setItem(row, 2, QTableWidgetItem("排队"))
        self.table.setItem(row, 3, QTableWidgetItem("0.0 s"))
        if detail:
            self.append_log(f"[{name}] {detail}")
        worker.progressed.connect(self._on_progress, Qt.QueuedConnection)
        worker.finished.connect(self._worker_finished, Qt.QueuedConnection)
        worker.start()
        self.update_resources()
        return task_id

    def append_log(self, message: str) -> None:
        if not message:
            return
        self.log.appendPlainText(time.strftime("%H:%M:%S  ") + str(message))

    def update_resources(self) -> None:
        try:
            budget = self.context.probe.budget()
        except Exception:  # noqa: BLE001
            return
        text = (f"负载估计 {budget.cores_available}/{budget.cores_total} 核可用 · "
                f"可用内存 {budget.memory_available_gb:.0f} GB")
        if budget.campaign_active:
            text += f" · 生产任务运行中（{budget.campaign_note}）"
        self.resource_label.setText(text)

    # ------------------------------------------------------------------ slots
    @Slot()
    def _worker_finished(self) -> None:
        worker = self.sender()
        task_id = worker.task_id
        on_result, on_error = self._callbacks.pop(task_id)
        try:
            if self._stopping:
                return
            if worker.error:
                self._on_failed(task_id, worker.error)
                if on_error:
                    on_error(worker.error)
            else:
                self._on_done(task_id, worker.result, on_result)
        finally:
            self._workers.pop(task_id, None)
            worker.deleteLater()

    @Slot(str, int, str)
    def _on_progress(self, task_id: str, percent: int, message: str) -> None:
        row = self._rows.get(task_id)
        if self._stopping or row is None:
            return
        bar = self.table.cellWidget(row, 1)
        if isinstance(bar, QProgressBar):
            bar.setValue(percent)
        self.table.setItem(row, 2, QTableWidgetItem("运行中"))
        if message:
            self.append_log(message)

    def _on_done(self, task_id: str, result: Any, callback: Callable | None) -> None:
        row = self._rows.get(task_id)
        if row is not None:
            bar = self.table.cellWidget(row, 1)
            if isinstance(bar, QProgressBar):
                bar.setValue(100)
            item = QTableWidgetItem("完成")
            item.setForeground(QColor("#2f855a"))
            self.table.setItem(row, 2, item)
            self._update_elapsed(task_id, row)
        if callback:
            try:
                callback(result)
            except Exception:  # noqa: BLE001
                self.append_log(traceback.format_exc())
        self.context.changed()

    def _on_failed(self, task_id: str, message: str) -> None:
        row = self._rows.get(task_id)
        if row is not None:
            item = QTableWidgetItem("失败")
            item.setForeground(QColor("#c53030"))
            self.table.setItem(row, 2, item)
            self._update_elapsed(task_id, row)
        self.append_log(f"任务失败：{message}")

    def _update_elapsed(self, task_id: str, row: int) -> None:
        worker = self._workers.get(task_id)
        if worker:
            self.table.setItem(row, 3, QTableWidgetItem(f"{time.time() - worker.started_at:.1f} s"))

    @staticmethod
    def _worker_running(worker: Worker | None) -> bool:
        try:
            return worker is not None and worker.isRunning()
        except RuntimeError:
            return False

    def _cancel_selected(self) -> None:
        rows = sorted({index.row() for index in self.table.selectedIndexes()})
        for task_id, row in self._rows.items():
            if row in rows:
                worker = self._workers.get(task_id)
                if self._worker_running(worker):
                    worker.cancel()
                    self.append_log(f"已请求取消：{worker.name}")
                    self.table.setItem(row, 2, QTableWidgetItem("取消中"))

    def _clear_finished(self) -> None:
        keep = []
        for task_id, row in sorted(self._rows.items(), key=lambda item: -item[1]):
            # Keep the row until the queued finished slot has read its result.
            if task_id in self._workers:
                keep.append(task_id)
                continue
            self.table.removeRow(row)
        self._rows = {task_id: index for index, task_id in enumerate(reversed(keep))}

    def timerEvent(self, event) -> None:  # noqa: N802 - Qt API
        for task_id, row in list(self._rows.items()):
            worker = self._workers.get(task_id)
            if self._worker_running(worker):
                item = QTableWidgetItem(f"{time.time() - worker.started_at:.1f} s")
                self.table.setItem(row, 3, item)
        self.update_resources()

    def request_shutdown(self) -> None:
        self._stopping = True
        for worker in self._workers.values():
            worker.cancel()
