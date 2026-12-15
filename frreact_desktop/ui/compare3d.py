"""Side-by-side 3D comparison with independent or synchronised cameras."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QLabel, QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from .view3d import View3DPage


class Compare3DPage(QWidget):
    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._syncing = False
        self._build()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        header = QHBoxLayout()
        title = QLabel("三维并排比较 · 两个原生场数据（独立或同步视角）")
        title.setStyleSheet("font-size:15px; font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        self.sync_check = QCheckBox("同步视角")
        self.sync_check.setChecked(True)
        self.reset_button = QPushButton("重置两侧视角")
        header.addWidget(self.sync_check)
        header.addWidget(self.reset_button)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Horizontal)
        self.left = View3DPage(self.context, self)
        self.right = View3DPage(self.context, self)
        self.left.set_compact(True)
        self.right.set_compact(True)
        splitter.addWidget(self._wrap(self.left, "A"))
        splitter.addWidget(self._wrap(self.right, "B"))
        splitter.setSizes([780, 780])
        layout.addWidget(splitter, 1)

        self.reset_button.clicked.connect(self._reset_both)
        self.left.cameraMoved.connect(lambda: self._sync_from(self.left, self.right))
        self.right.cameraMoved.connect(lambda: self._sync_from(self.right, self.left))

    def _wrap(self, page: View3DPage, label: str) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        caption = QLabel(label)
        caption.setStyleSheet(
            "font-weight:600; color:#2b6cb0; background:#ebf8ff;"
            "border-radius:4px; padding:2px 8px;")
        layout.addWidget(caption)
        layout.addWidget(page, 1)
        return container

    def _sync_from(self, source: View3DPage, target: View3DPage) -> None:
        if not self.sync_check.isChecked() or self._syncing:
            return
        self._syncing = True
        try:
            target.apply_camera_state(source.camera_state())
        finally:
            self._syncing = False

    def _reset_both(self) -> None:
        self._syncing = True
        try:
            self.left._reset_camera()
            self.right._reset_camera()
        finally:
            self._syncing = False

    def set_pair(self, field_a: str, field_b: str,
                 variable: str = "pH") -> None:
        if field_a:
            self.left.load_field_set(field_a, variable=variable)
        if field_b:
            self.right.load_field_set(field_b, variable=variable)
        if self.sync_check.isChecked():
            self._syncing = True
            try:
                self.right.apply_camera_state(self.left.camera_state())
            finally:
                self._syncing = False
