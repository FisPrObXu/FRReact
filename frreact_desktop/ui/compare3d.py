"""Side-by-side 3D comparison with independent camera and variable links."""
from __future__ import annotations

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from .view3d import View3DPage
from .language import variable_label


class Compare3DPage(QWidget):
    def __init__(self, context, parent: QWidget | None = None):
        super().__init__(parent)
        self.context = context
        self._syncing = False
        self._build()
        context.catalogChanged.connect(self.refresh)

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        header = QHBoxLayout()
        title = QLabel("三维比较")
        title.setStyleSheet("font-size:15px; font-weight:600;")
        header.addWidget(title)
        header.addStretch(1)
        self.sync_check = QCheckBox("同步视角")
        self.sync_check.setChecked(True)
        self.sync_variable_check = QCheckBox("同步变量")
        self.sync_variable_check.setChecked(True)
        self.sync_variable_check.setToolTip("勾选时以左侧为准，之后任一侧更改变量或分量都会同步。")
        self.sync_notice = QLabel()
        self.sync_notice.setStyleSheet("color:#ae5900")
        self.sync_notice.setWordWrap(True)
        self.sync_notice.hide()
        self.reset_button = QPushButton("重置两侧视角")
        refresh = QPushButton("刷新场列表")
        refresh.clicked.connect(self.refresh)
        header.addWidget(refresh)
        header.addWidget(self.sync_check)
        header.addWidget(self.sync_variable_check)
        header.addWidget(self.reset_button)
        layout.addLayout(header)
        layout.addWidget(self.sync_notice)

        splitter = QSplitter(Qt.Horizontal)
        self.left = View3DPage(self.context, self, comparison=True)
        self.right = View3DPage(self.context, self, comparison=True)
        self.left.set_compact(True)
        self.right.set_compact(True)
        splitter.addWidget(self._wrap(self.left, "A"))
        splitter.addWidget(self._wrap(self.right, "B"))
        splitter.setSizes([780, 780])
        layout.addWidget(splitter, 1)

        self.reset_button.clicked.connect(self._reset_both)
        self.sync_check.toggled.connect(lambda: self._sync_from(self.left, self.right))
        self.left.cameraMoved.connect(lambda: self._sync_from(self.left, self.right))
        self.right.cameraMoved.connect(lambda: self._sync_from(self.right, self.left))
        self.sync_variable_check.toggled.connect(lambda: self._sync_variable(self.left))
        self.left.variableChanged.connect(lambda: self._sync_variable(self.left))
        self.right.variableChanged.connect(lambda: self._sync_variable(self.right))

    def _wrap(self, page: View3DPage, label: str) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        caption = QLabel(label)
        caption.setStyleSheet(
            "font-weight:600; color:#2b6cb0; background:#ebf8ff;"
            "border-radius:4px; padding:2px 8px;")
        row = QHBoxLayout()
        row.addWidget(caption)
        page.run_combo = QComboBox()
        for combo in (page.run_combo, page.field_combo):
            combo.setMinimumWidth(75)
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(6)
        for combo in (page.run_combo, page.field_combo, page.variable_combo):
            combo.currentTextChanged.connect(combo.setToolTip)
        row.addWidget(QLabel("计算任务"))
        row.addWidget(page.run_combo, 1)
        layout.addLayout(row)
        fields = QHBoxLayout()
        fields.addWidget(QLabel("阶段 / 快照"))
        fields.addWidget(page.field_combo, 1)
        page.field_combo.show()
        layout.addLayout(fields)
        page.run_combo.currentIndexChanged.connect(lambda: self._choose_run(page))
        page.field_combo.currentIndexChanged.connect(lambda: self._align_new_scene(page))
        layout.addWidget(page, 1)
        return container

    def _other(self, page):
        return self.right if page is self.left else self.left

    def _align_new_scene(self, page):
        for combo in (page.run_combo, page.field_combo, page.variable_combo):
            combo.setToolTip(combo.currentText())
        self._sync_from(self._other(page), page)
        self._sync_variable(self._other(page))

    def _sync_variable(self, source):
        # match_variable blocks both selectors and renders once. It never
        # changes the run, stage, camera, or variable on a failed match.
        target = self._other(source)
        self.sync_notice.hide()
        if (not self.sync_variable_check.isChecked() or
                source._image_data is None or target._image_data is None):
            return
        if not target.match_variable(source):
            self.sync_notice.setText("未同步变量。另一侧缺少相同变量、单位或分量，保留原选择。")
            self.sync_notice.show()

    def _choose_run(self, page):
        run = str(page.run_combo.currentData() or "")
        other = self._other(page)
        fields = self.context.catalog.field_sets(run)
        preferred = next((r["id"] for r in fields if r["id"] != other.field_combo.currentData()), "")
        page.set_run(run, preferred, page.variable_combo.currentData() or "pH")
        self._align_new_scene(page)

    def refresh(self):
        # A deleted field leaves an empty pane until an explicit new selection,
        # including across later commits and language changes.
        panes = (self.left, self.right)
        runs = [s.run_combo.currentData() or getattr(s, "_requested_run", "") for s in panes]
        fields = [s.field_combo.currentData() or getattr(s, "_requested_field", "") for s in panes]
        self._populate(runs, fields, "")

    def _populate(self, runs, fields, variable):
        catalog = self.context.catalog
        rows = catalog.list_runs(has_fields=True, limit=-1)
        available = {r["id"] for r in rows}
        for index, side in enumerate((self.left, self.right)):
            combo = side.run_combo
            run = runs[index]
            if run not in available:
                run = rows[min(index, len(rows)-1)]["id"] if rows and not run else ""
            with QSignalBlocker(combo):
                combo.clear()
                for r in rows:
                    label = r["title"] or r["name"]
                    variable_label(combo, f"{label} · {r['id']}", r["id"])
                combo.setCurrentIndex(combo.findData(run))
            preferred = fields[index]
            if index and not preferred and run == self.left.run_combo.currentData():
                preferred = next((r["id"] for r in catalog.field_sets(run)
                                  if r["id"] != self.left.field_combo.currentData()), "")
            side.set_run(run or runs[index] or "", preferred or "", variable)
            for widget in (combo, side.field_combo, side.variable_combo):
                widget.setToolTip(widget.currentText())
        self._sync_from(self.left, self.right)
        self._sync_variable(self.left)

    def _sync_from(self, source: View3DPage, target: View3DPage) -> None:
        if (not self.sync_check.isChecked() or self._syncing
                or source._image_data is None or target._image_data is None):
            return
        self._syncing = True
        try:
            # Transfer orientation, relative pan and zoom across different CT extents.
            state = source.camera_state()
            a, b = source._image_data, target._image_data
            if a.GetLength() and b.GetLength():
                ratio = b.GetLength() / a.GetLength()
                for key in ("position", "focal_point"):
                    state[key] = [y + ratio * (v - x) for v, x, y in
                                  zip(state[key], a.GetCenter(), b.GetCenter())]
                state["parallel_scale"] *= ratio
            target.apply_camera_state(state)
        finally:
            self._syncing = False

    def _reset_both(self) -> None:
        self._syncing = True
        try:
            self.left._reset_camera()
            self.right._reset_camera()
        finally:
            self._syncing = False

    def set_pair(self, field_a="", field_b="", variable="pH", *, runs=()):
        ids = list(runs[:2])
        if len(ids) == 1:
            ids.append(ids[0])
        ids += [""] * (2 - len(ids))
        for i, field in enumerate((field_a, field_b)):
            row = self.context.catalog.get_field_set(field) if field else None
            if row:
                ids[i] = row["run_id"]
        if field_a and not field_b and not ids[1]:
            ids[1] = ids[0]
        self._populate(ids, [field_a, field_b], variable)
