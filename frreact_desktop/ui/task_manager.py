"""Task manager dock: background work, progress, logs, cancellation."""
from __future__ import annotations

import time
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QProgressBar, QPushButton,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)


class Worker(QThread):
    progressed = Signal(int, str)
    finished_ok = Signal(object)
    failed = Signal(str)
    logged = Signal(str)

    def __init__(self, name: str, work: Callable[[Callable[[int, str], None], Callable[[], bool]], Any]):
        super().__init__()
        self.name = name
        self._work = work
        self._cancel = False
        self.started_at = time.time()

    def cancel(self) -> None:
        self._cancel = True

    @property
    def cancelled(self) -> bool:
        return self._cancel

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            def progress(percent: int, message: str = "") -> None:
                self.progressed.emit(int(percent), message)
                if message:
                    self.logged.emit(message)

            result = self._work(progress, lambda: self._cancel)
            self.finished_ok.emit(result)
        except Exception as exc:  # noqa: BLE001 - surfaced in the task dock
            self.failed.emit(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")


class TaskManager(QWidget):
    """Bottom dock: tasks, progress, resources and logs."""

    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._workers: dict[str, Worker] = {}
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
        worker = Worker(name, work)
        task_id = f"task-{int(time.time() * 1000)}-{len(self._workers)}"
        self._workers[task_id] = worker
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
        worker.progressed.connect(lambda pct, message, tid=task_id: self._on_progress(tid, pct, message))
        worker.logged.connect(self.append_log)
        worker.finished_ok.connect(lambda result, tid=task_id, cb=on_result: self._on_done(tid, result, cb))
        worker.failed.connect(lambda message, tid=task_id: self._on_failed(tid, message))
        if on_error is not None:
            worker.failed.connect(on_error)
        # Forget the Python wrapper when the C++ QThread is gone; otherwise the
        # timer can call isRunning() on an already-deleted Worker.
        worker.finished.connect(lambda tid=task_id: self._workers.pop(tid, None))
        worker.finished.connect(worker.deleteLater)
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
    def _on_progress(self, task_id: str, percent: int, message: str) -> None:
        row = self._rows.get(task_id)
        if row is None:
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
            worker = self._workers.get(task_id)
            if self._worker_running(worker):
                keep.append(task_id)
                continue
            self.table.removeRow(row)
            self._workers.pop(task_id, None)
        self._rows = {task_id: index for index, task_id in enumerate(reversed(keep))}
        # rebuild row mapping after removals
        self._rows = {}
        for row in range(self.table.rowCount()):
            name = self.table.item(row, 0).text() if self.table.item(row, 0) else ""
            for task_id, worker in self._workers.items():
                if worker.name == name:
                    self._rows[task_id] = row
                    break

    def timerEvent(self, event) -> None:  # noqa: N802 - Qt API
        for task_id, row in list(self._rows.items()):
            worker = self._workers.get(task_id)
            if self._worker_running(worker):
                item = QTableWidgetItem(f"{time.time() - worker.started_at:.1f} s")
                self.table.setItem(row, 3, item)
        self.update_resources()

    def shutdown(self) -> None:
        for worker in list(self._workers.values()):
            if self._worker_running(worker):
                worker.cancel()
                worker.wait(1500)
