"""Per-view CT and native-index opacity controls. Checks only select batch edits."""
import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QSizePolicy, QSlider, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)


def _scroll_rows(layout):
    area = QScrollArea()
    area.setWidgetResizable(True)
    content = QWidget()
    rows = QVBoxLayout(content)
    rows.setAlignment(Qt.AlignTop)
    area.setWidget(content)
    layout.addWidget(area, 1)
    return area, rows


def _level(row, value, edit, release):
    slider = QSlider(Qt.Horizontal)
    slider.setRange(0, 100)
    slider.setMinimumWidth(92)
    slider.setValue(value)
    row.addWidget(slider, 1)
    spin = QSpinBox()
    spin.setRange(0, 100)
    spin.setSuffix("%")
    spin.setKeyboardTracking(False)
    spin.setValue(value)
    row.addWidget(spin)
    slider.valueChanged.connect(spin.setValue)
    slider.sliderReleased.connect(release)
    spin.valueChanged.connect(slider.setValue)
    spin.valueChanged.connect(lambda val: edit(val, slider.isSliderDown()))
    return slider, spin


class _OpacityBox(QFrame):
    """An inclusive, zero-based selection in the original XYZ grid."""

    def __init__(self, owner, bounds, value):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self.title = QLabel()
        header.addWidget(self.title)
        self.slider, self.level = _level(header, value, lambda _, dragging: owner._queue(dragging),
                                         owner._release)
        remove = QPushButton("移除")
        remove.setAutoDefault(False)
        remove.clicked.connect(lambda: owner.remove_box(self))
        header.addWidget(remove)
        layout.addLayout(header)
        coords = QGridLayout()
        self.limits = []
        for axis, size, (lo, hi) in zip("XYZ", owner.shape, bounds, strict=True):
            row = len(self.limits)
            coords.addWidget(QLabel(axis), row, 0)
            lower, upper = QSpinBox(), QSpinBox()
            for col, (spin, val) in enumerate(((lower, lo), (upper, hi)), 1):
                spin.setRange(0, size - 1)
                spin.setValue(val)
                spin.setKeyboardTracking(False)
                coords.addWidget(spin, row, col)
            lower.valueChanged.connect(lambda v, other=upper: self._bound(owner, other, max, v))
            upper.valueChanged.connect(lambda v, other=lower: self._bound(owner, other, min, v))
            self.limits.append((lower, upper))
        layout.addLayout(coords)

    def _bound(self, owner, other, clamp, value):
        with QSignalBlocker(other):
            other.setValue(clamp(other.value(), value))
        owner._queue(False)

    def bounds(self):
        return [[lo.value(), hi.value()] for lo, hi in self.limits]


class RegionOpacity(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.button = QToolButton()
        self.button.setEnabled(False)
        self.button.setText("分区…")
        self.button.setToolTip("逐区调整 CT 不透明度，或用 XYZ 原生索引添加自定义选区。")
        self.button.clicked.connect(self._show_editor)
        row.addWidget(self.button)
        row.addWidget(QLabel("不透明度"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setMinimumWidth(78)
        self.slider.setMaximumWidth(140)
        self.slider.setValue(60)
        row.addWidget(self.slider)
        self.value = QLabel("60%")
        self.value.setMinimumWidth(self.value.fontMetrics().horizontalAdvance("100%"))
        row.addWidget(self.value)
        self.slider.valueChanged.connect(self._edit)
        self.slider.sliderReleased.connect(self._release)
        self.default = 60
        self.checks = {}
        self.sliders = {}
        self.spins = {}
        self.levels = {}
        self.weights = {}
        self.boxes = []
        self.shape = ()
        self.scope = None
        self._pending = False
        self.preview = QTimer(self, singleShot=True, interval=70)
        self.preview.timeout.connect(self._release)
        # View3DPage places this child beside its own canvas. A separate Tool
        # window could outlive its tab and be blocked by a sibling modal dialog.
        self.dialog = QFrame(self)
        self.dialog.setFrameShape(QFrame.StyledPanel)
        self.dialog.setMinimumWidth(242)
        self.dialog.setMaximumWidth(480)
        self.dialog.hide()
        layout = QVBoxLayout(self.dialog)
        header = QHBoxLayout()
        title = QLabel("分区不透明度")
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        header.addWidget(title, 1)
        self.close_button = QToolButton()
        self.close_button.setText("关闭")
        self.close_button.clicked.connect(self.dialog.hide)
        header.addWidget(self.close_button)
        layout.addLayout(header)
        self.zero_transparent = QCheckBox("零值区域透明")
        self.zero_transparent.setToolTip("仅隐藏原始值等于零的区域，保留微量值和负值。不改变计算数据。")
        self.zero_transparent.toggled.connect(lambda _: self._queue(False))
        layout.addWidget(self.zero_transparent)
        self.box_scroll, content = _scroll_rows(layout)
        content.setContentsMargins(5, 5, 5, 5)
        note = QLabel("0% 透明，100% 不透明。行内滑块只调整本行。")
        note.setWordWrap(True)
        content.addWidget(note)
        self.regions = QWidget()
        regions = QVBoxLayout(self.regions)
        regions.setContentsMargins(0, 0, 0, 0)
        buttons = QHBoxLayout()
        regions.addWidget(QLabel("CT 批量调整"))
        for text, checked in (("全选", True), ("清空选择", False)):
            button = QPushButton(text)
            button.setAutoDefault(False)
            button.clicked.connect(lambda _, selected=checked: self._select(selected))
            buttons.addWidget(button)
        regions.addLayout(buttons)
        note = QLabel("勾选决定主滑块的调整范围。混合格按各区体积分数加权。")
        note.setWordWrap(True)
        regions.addWidget(note)
        self.region_rows = QVBoxLayout()
        regions.addLayout(self.region_rows)
        content.addWidget(self.regions)
        self.add_button = QPushButton("添加 XYZ 选区")
        self.add_button.setAutoDefault(False)
        self.add_button.clicked.connect(self.add_box)
        content.addWidget(self.add_button)
        note = QLabel("原生索引从 0 开始，包含两端。选区覆盖 CT 和整体不透明度，重叠处以下方选区为准。")
        note.setWordWrap(True)
        content.addWidget(note)
        self.box_rows = QVBoxLayout()
        content.addLayout(self.box_rows)
        self.box_scroll.verticalScrollBar().rangeChanged.connect(self._scroll_to_added)
        self._show_added = False

    def _show_editor(self):
        self.dialog.setVisible(self.dialog.isHidden())
        if self.dialog.isVisible():
            self.zero_transparent.setFocus(Qt.OtherFocusReason)

    def configure(self, weights, roles, shape=(), scope=None):
        self.preview.stop()
        self._pending = False
        self.shape = shape or (next(iter(weights.values())).shape if weights else ())
        keep = scope is not None and scope == self.scope
        self.scope = scope
        if not keep:
            self._clear_boxes()
            with QSignalBlocker(self.zero_transparent):
                self.zero_transparent.setChecked(False)
        if not self.shape:
            self.dialog.hide()
        self.button.setEnabled(bool(self.shape))
        self.weights = weights
        levels = self.levels if keep else {}
        selected = {k: c.isChecked() for k, c in self.checks.items()} if keep else {}
        self.levels = {key: levels.get(key, self.default) for key in weights}
        self.checks = {}
        self.sliders = {}
        self.spins = {}
        self.regions.setVisible(bool(weights))
        while self.region_rows.count():
            self.region_rows.takeAt(0).widget().deleteLater()
        for key in sorted(weights):
            panel = QWidget()
            section = QVBoxLayout(panel)
            section.setContentsMargins(0, 3, 0, 3)
            section.setSpacing(2)
            name = QHBoxLayout()
            check = QCheckBox(f"CT {key}")
            role = QLabel(roles.get(key, ""))
            role.setWordWrap(True)
            role.setTextFormat(Qt.PlainText)
            role.setBuddy(check)
            name.addWidget(check)
            name.addWidget(role, 1)
            section.addLayout(name)
            check.setChecked(selected.get(key, True))
            check.toggled.connect(self._sync)
            self.checks[key] = check
            row = QHBoxLayout()
            section.addLayout(row)
            self.sliders[key], self.spins[key] = _level(
                row, self.levels[key], lambda v, drag, k=key: self._single(k, v, drag), self._release)
            self.region_rows.addWidget(panel)
        self._sync()

    def _single(self, key, value, dragging):
        self.levels[key] = value
        self._sync()
        self._queue(dragging)

    def add_box(self):
        bounds = [[n // 4, (3 * n - 1) // 4] for n in self.shape]
        self._show_added = True
        self._append_box(bounds, 0)
        self._queue(False)

    def _scroll_to_added(self, minimum, maximum):
        if self._show_added:
            self.box_scroll.verticalScrollBar().setValue(maximum)
            self._show_added = False

    def _append_box(self, bounds, level):
        box = _OpacityBox(self, bounds, level)
        self.boxes.append(box)
        self.box_rows.addWidget(box)
        self._sync()

    def remove_box(self, box):
        self._show_added = False
        self.boxes.remove(box)
        self.box_rows.removeWidget(box)
        box.deleteLater()
        self._sync()
        self._queue(False)

    def _clear_boxes(self):
        self._show_added = False
        while self.boxes:
            box = self.boxes.pop()
            self.box_rows.removeWidget(box)
            box.deleteLater()

    def box_settings(self):
        return [dict(bounds=b.bounds(), opacity=b.level.value()) for b in self.boxes]

    def _select(self, on):
        for check in self.checks.values():
            with QSignalBlocker(check):
                check.setChecked(on)
        self._sync()

    def _sync(self):
        chosen = [self.levels[k] for k, c in self.checks.items() if c.isChecked()]
        label = "分区…"
        if self.checks:
            label += f"  CT {len(chosen)}/{len(self.checks)}"
            for key, val in self.levels.items():
                if self.spins[key].value() != val:
                    with QSignalBlocker(self.spins[key]):
                        self.sliders[key].setValue(val)
        else:
            chosen = [self.default]
        if self.boxes:
            label += f"  XYZ ×{len(self.boxes)}"
            for n, box in enumerate(self.boxes, 1):
                box.title.setText(f"XYZ {n}")
        self.button.setText(label)
        self.slider.setEnabled(bool(chosen))
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(sum(chosen)/len(chosen)) if chosen else 0)
        self.value.setText(f"{chosen[0]}%" if len(set(chosen)) == 1 else ("≠" if chosen else "—"))
        self.value.setToolTip("各区不透明度不同，拖动后将使用相同值。" if len(set(chosen)) > 1 else "")

    def _edit(self, value):
        if self.checks:
            if not any(c.isChecked() for c in self.checks.values()):
                return
            for key, check in self.checks.items():
                if check.isChecked():
                    self.levels[key] = value
        if not self.checks or all(c.isChecked() for c in self.checks.values()):
            self.default = value
        self._sync()
        self._queue(self.slider.isSliderDown())

    def _queue(self, dragging):
        self._pending = dragging
        if self._pending:
            if not self.preview.isActive():
                self.preview.start()
        else:
            self.changed.emit()

    def _release(self):
        self.preview.stop()
        if self._pending:
            self._pending = False
            self.changed.emit()

    def alpha(self, shape, stride=1):
        if self.weights:
            alpha = np.zeros(shape, np.float32)
            for key, weight in self.weights.items():
                alpha += weight * (self.levels[key] / 100.)
        else:
            alpha = np.full(shape, self.default / 100., np.float32)
        for box in self.boxes:
            region = tuple(slice((lo + stride - 1) // stride, hi // stride + 1)
                           for lo, hi in box.bounds())
            alpha[region] = box.level.value() / 100.
        return np.clip(alpha, 0., 1.)

    def restore(self, default, levels, selection, boxes=(), *, zero_transparent=False):
        with QSignalBlocker(self.zero_transparent):
            self.zero_transparent.setChecked(bool(zero_transparent))
        self.default = max(0, min(100, int(default)))
        for key, check in self.checks.items():
            self.levels[key] = max(0, min(100, int(levels.get(str(key), levels.get(key, self.default)))))
            with QSignalBlocker(check):
                check.setChecked(selection is None or key in selection)
        self._clear_boxes()
        for box in boxes:
            bounds = box["bounds"]
            if len(bounds) == len(self.shape) == 3 and all(
                    0 <= lo <= hi < n for (lo, hi), n in zip(bounds, self.shape, strict=True)):
                self._append_box(bounds, box["opacity"])
        self._sync()
